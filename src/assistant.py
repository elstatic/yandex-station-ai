"""Main Pipecat voice assistant pipeline for rooted Yandex Station (or local ALSA audio).

Pipeline:
  StationInput (ALSA / SSH 6-ch + FDAF AEC)
    -> WakeGate (offline Vosk wake-word spotter, LED control, earcons)
    -> DeepgramSTTService (streaming Russian/multilingual ASR)
    -> EchoFilter (echo rejection, voice volume/stop commands, barge-in)
    -> LLMContextAggregatorPair (Silero VAD + turn strategy)
    -> BrainLLM (pluggable TalkerBrain / FastBrain / Claude / Codex / custom CLI)
    -> FishHttpTTS (or WebSocket FishAudioTTSService with SeamFixer)
    -> StationOutput (persistent aplay with 4 KB pipe and accurate audible tracking)

Run:
    python -m src.assistant
"""

import asyncio
import collections
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import wave

# Allow running both as `python -m src.assistant` and `python src/assistant.py`.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __package__ in (None, ""):
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    __package__ = "src"

try:
    from dotenv import load_dotenv

    load_dotenv(os.environ.get("ENV_FILE", os.path.join(REPO_ROOT, ".env")))
except ImportError:
    pass

from loguru import logger
from vosk import KaldiRecognizer, Model as VoskModel, SetLogLevel

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.fish.tts import FishAudioTTSService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from .brain import make_brain
from .denoise import Clean
from .fish_tts import FishHttpTTS
from .seam import SeamFixer
from .station_io import (
    KEY_MUTE,
    KEY_VOICE,
    KEY_VOLDOWN,
    KEY_VOLUP,
    Aec,
    Station,
    tonal_fraction,
)

SR_IN = 16000
SR_OUT = 44100

DATA_DIR = os.path.abspath(os.path.expanduser(os.environ.get("DATA_DIR", os.path.join(REPO_ROOT, "data"))))
RUN_DIR = os.path.abspath(os.path.expanduser(os.environ.get("RUN_DIR", os.path.join(REPO_ROOT, "run"))))
LOG_FILE = os.environ.get("LOG_FILE", os.path.join(DATA_DIR, "assistant.log"))
VOSK_MODEL_DIR = os.environ.get(
    "VOSK_MODEL_DIR", os.path.join(REPO_ROOT, "models", "vosk-model-small-ru-0.22")
)
CONTROL_SOCK = os.environ.get("STATION_CONTROL_SOCK", os.path.join(RUN_DIR, "control.sock"))
VOLUME_BIN = os.environ.get("STATION_VOLUME_BIN", os.path.join(REPO_ROOT, "bin", "station-volume"))
SAMPLES_DIR = os.environ.get("SPEAKER_SAMPLES_DIR", os.path.join(DATA_DIR, "speaker", "samples"))

FIRST_TIMEOUT_S = float(os.environ.get("FIRST_TIMEOUT_SECS", "6.0"))
FOLLOWUP_S = float(os.environ.get("FOLLOWUP_SECS", "12.0"))
OUT_AHEAD_S = float(os.environ.get("OUT_AHEAD_SECS", "2.0"))
PREBUF_S = float(os.environ.get("PREBUF_SECS", "0.25"))
DUCK_VAD = float(os.environ.get("DUCK_VAD", "1.01"))
DUCK_LEVEL = float(os.environ.get("DUCK_LEVEL", "0.37"))
VOSK_CLEAN = os.environ.get("VOSK_CLEAN", "agc").strip().lower()
MAX_SPOKEN_SENTENCES = int(os.environ.get("MAX_SPOKEN_SENTENCES", "6"))
MERGE_WINDOW_S = float(os.environ.get("MERGE_WINDOW_SECS", "1.5"))
MUTE_TAIL_S = float(os.environ.get("MUTE_TAIL_SECS", "0.5"))
DANGLING_WAIT_S = float(os.environ.get("DANGLING_WAIT_SECS", "2.5"))
BRAIN_FIRST_TIMEOUT_S = float(os.environ.get("BRAIN_FIRST_TIMEOUT_SECS", "60"))
SAMPLES_MAX = 2000
SAMPLES_MAX_BYTES = 300 * 1024**2

DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "").strip()
FISH_API_KEY = os.environ.get("FISH_AUDIO_API_KEY", "").strip()
FISH_VOICE_ID = os.environ.get("FISH_VOICE_ID", "").strip()
FISH_MODEL = os.environ.get("FISH_MODEL", "s1").strip()
FISH_PROXY = os.environ.get("FISH_PROXY", "").strip() or None


def _build_wake_patterns():
    raw = os.environ.get("WAKE_WORDS", "ассистент,джарвис,колонка")
    words = [w.strip() for w in raw.split(",") if w.strip()]
    if not words:
        words = ["ассистент"]
    escaped = [re.escape(w) for w in words]
    # Allow Russian inflectional endings on wake words when ≥4 chars.
    stems = [re.escape(w[:-1]) + r"\w*" if len(w) >= 5 and re.fullmatch(r"[а-яёА-ЯЁ]+", w) else re.escape(w) for w in words]
    pattern = r"\b(?:" + "|".join(stems) + r")\b"
    wake_re = re.compile(pattern, re.I)
    prefix_re = re.compile(r"^\s*(?:" + "|".join(stems) + r")[\s,.:!?—-]*", re.I)
    return words, wake_re, prefix_re


WAKE_WORD_LIST, WAKE_RE, NAME_PREFIX_RE = _build_wake_patterns()

_bye_raw = os.environ.get("BYE_WORDS", "пока,стоп,хватит,до свидания,отбой")
BYE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w.strip()) for w in _bye_raw.split(",") if w.strip()) + r")\b",
    re.I,
)

DANGLING_RE = re.compile(
    r"(\b(и|а|но|что|чтобы|потому|если|или|как|в|на|с|к|по|про|для|за|из|от|у|о|об|до|при|"
    r"ну|это|типа|вот|короче|значит|когда|который|которая|которые|ээ+|эм+|мм+)|,)[\s?.!…]*$",
    re.I,
)

BARGE_STOP = re.compile(
    r"\b(стоп|хватит|подожди|погоди|тихо|нет|замолчи|замолкни|останов\w*|прекрат\w*|"
    r"притормоз\w*|довольно|достаточно)\b",
    re.I,
)
PURE_END = re.compile(
    r"стоп|хватит|замолчи|замолкни|останов\w*|прекрат\w*|довольно|достаточно|всё|все|пока|отбой|ладно|спасибо",
    re.I,
)
WORDNUM = {
    "ноль": "0",
    "один": "1",
    "одна": "1",
    "два": "2",
    "две": "2",
    "три": "3",
    "четыре": "4",
    "пять": "5",
    "шесть": "6",
    "семь": "7",
    "восемь": "8",
    "девять": "9",
    "десять": "10",
    "половину": "5",
    "половина": "5",
    "максимум": "10",
    "минимум": "1",
}
VOL_LEVEL = re.compile(
    r"^\W*(?:сделай\s+|поставь\s+|давай\s+)?громкость\W+(?:на\s+)?(\d{1,3}|"
    + "|".join(WORDNUM)
    + r")\W*(?:процент\w*)?\W*$",
    re.I,
)
PURE_VOL_UP = re.compile(r"громче|погромче|прибав\w*|увелич\w*", re.I)
PURE_VOL_DOWN = re.compile(r"тише|потише|убав\w*|уменьш\w*", re.I)
PURE_VOL_ANY = re.compile(
    r"сделай|ещ[её]|чуть|чуточку|немного|немножко|сильно|намного|гораздо|много|"
    r"громкость|звук|пожалуйста|давай|можно|ну",
    re.I,
)
PURE_WAIT = re.compile(r"погоди|подожди|секунд\w*|сек|притормоз\w*|минут\w*|момент|тихо|стой", re.I)
SPOKEN_VOL = re.compile(r"\b(громче|погромче|тише|потише)\b", re.I)
SPOKEN_STOP = re.compile(r"\b(стоп|хватит|замолчи|замолкни|останов\w*|прекрат\w*|довольно)\b", re.I)
STOP_WORDS = re.compile(r"\b(стоп|хватит|выключ\w*|выруб\w*|тише|пауз\w*|замолч\w*|останов\w*)\b", re.I)
BARGE_FILLER = {
    "а", "м", "мм", "ммм", "угу", "ага", "э", "ээ", "эм", "ну", "о", "ой", "ах", "хм", "да", "и", "у", "ох"
}

STATE = {"sound_at": 0.0}
TIMINGS: dict[str, float] = {}
PLAYER = None
STATION = None


def log(*args):
    line = f"{datetime.datetime.now():%F %T.%f}"[:-3] + " " + " ".join(str(x) for x in args)
    print(line, flush=True)
    if LOG_FILE:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(LOG_FILE)), exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def _make_tick() -> bytes:
    """Short soft 520 Hz Hann-windowed chime played while waiting on a slow LLM response."""
    import numpy as np

    t = np.arange(int(SR_OUT * 0.06)) / SR_OUT
    b = (np.sin(2 * np.pi * 520 * t) * np.hanning(len(t)) * 0.35 * 32767).astype("<i2").tobytes()
    chunk = int(SR_OUT / 100) * 2 * 4
    return b + b"\x00" * (-len(b) % chunk)


TICK = _make_tick()


def remote_cmd(cmd: list[str]) -> list[str]:
    """Wrap command in `STATION_REMOTE` SSH prefix when controlling a remote speaker."""
    r = os.environ.get("STATION_REMOTE", "").strip()
    if not r:
        return cmd
    return shlex.split(r) + [" ".join(shlex.quote(c) for c in cmd)]


# ---------------- Audio transport (ALSA local / SSH remote / file) ----------------
class Speaker:
    """Persistent audio output stream keeping `aplay` continuously fed to prevent underrun clicks.

    Shrinks pipe buffer to 4 KB (`F_SETPIPE_SZ`) and sets a 100 ms ALSA buffer so `audible_until`
    closely reflects when sound actually leaves the speaker driver.
    """

    CHUNK_S = 0.02

    def __init__(self, mode: str, device: str, path: str, sr: int):
        self.mode = mode
        self.device = device
        self.path = path
        self.sr = sr
        self.bytes_out = 0
        self.prebuf = PREBUF_S
        self.q = collections.deque()
        self.lock = threading.Lock()
        self.alive = True
        self.audible_until = 0.0
        self.music_until = 0.0
        self.duck_until = 0.0
        self.duck = 0.3
        self.drop_until = 0.0
        self.speech_gain = 1.0
        self.lead = 0.0
        self.echo = collections.deque(maxlen=3000)
        self.n = int(sr * self.CHUNK_S) * 2

        if mode == "file":
            self.wav = wave.open(path, "wb")
            self.wav.setnchannels(1)
            self.wav.setsampwidth(2)
            self.wav.setframerate(sr)
        else:
            self.proc = subprocess.Popen(
                remote_cmd(
                    [
                        "aplay",
                        "-q",
                        "-D",
                        device,
                        "-f",
                        "S16_LE",
                        "-r",
                        str(sr),
                        "-c",
                        "1",
                        "-t",
                        "raw",
                        "--buffer-time=100000",
                        "--period-time=20000",
                    ]
                ),
                stdin=subprocess.PIPE,
                bufsize=0,
            )
            try:
                import fcntl

                fcntl.fcntl(self.proc.stdin.fileno(), 1031, 4096)  # F_SETPIPE_SZ
            except Exception as e:
                log("pipe size not set:", e)
            self.lead = 0.1 + 4096 / 2 / sr

        threading.Thread(target=self._run, daemon=True).start()

    def queued_s(self) -> float:
        with self.lock:
            return sum(len(x[0]) for x in self.q) / 2 / self.sr

    def put(self, pcm: bytes, speech=True):
        if time.monotonic() < self.drop_until:
            return
        with self.lock:
            self.q.append((pcm, speech))

    def flush(self):
        with self.lock:
            self.q.clear()

    def _take(self):
        out = b""
        speech = False
        if time.monotonic() - self._last_speech > 0.5 and self.q and self.q[0][1] is True:
            q = self.queued_s()
            if 0 < q < self.prebuf:
                if self._wait0 is None:
                    self._wait0 = time.monotonic()
                if time.monotonic() - self._wait0 < self.prebuf:
                    return b"", False
            self._wait0 = None
        with self.lock:
            while self.q and len(out) < self.n:
                x, sp = self.q.popleft()
                k = self.n - len(out)
                out += x[:k]
                speech = True if (sp is True or speech is True) else (sp or speech)
                if len(x) > k:
                    self.q.appendleft((x[k:], sp))
        return out, speech

    def _run(self):
        import numpy as np

        self._wait0 = None
        self.gaps = []
        self._gap = 0
        self._last_speech = -9.0
        self.speech_chunks = 0
        t0 = time.monotonic()
        sent = 0
        silence = b"\x00" * self.n

        while self.alive:
            b, speech = self._take()
            real = bool(b)
            now0 = time.monotonic()
            if speech == "music":
                self.music_until = now0 + self.lead + self.CHUNK_S
                if now0 < self.duck_until and b:
                    b = (np.frombuffer(b, "<i2").astype(np.float32) * self.duck).astype("<i2").tobytes()
            elif speech:
                if self.speech_gain != 1.0 and b:
                    b = (np.frombuffer(b, "<i2").astype(np.float32) * self.speech_gain).astype("<i2").tobytes()
                if self._gap:
                    self.gaps.append(self._gap * 20)
                self._gap = 0
                self._last_speech = now0
                self.speech_chunks += 1
            elif now0 - self._last_speech < 1.0:
                self._gap += 1
            elif self.speech_chunks:
                log(
                    f"playback: {self.speech_chunks * 20 / 1000:.1f}s speech, "
                    f"{len(self.gaps)} underrun gaps (ms):",
                    self.gaps[:30],
                )
                self.gaps = []
                self._gap = 0
                self.speech_chunks = 0

            b = b + silence[len(b) :]
            if self.mode == "file":
                dt = t0 + sent / 2 / self.sr - time.monotonic()
                if dt > 0:
                    time.sleep(dt)
                self.wav.writeframes(b)
            else:
                try:
                    self.proc.stdin.write(b)
                except Exception as e:
                    log("aplay died:", e)
                    os._exit(3)

            sent += len(b)
            now = time.monotonic()
            if real:
                self.bytes_out += len(b)
                if speech is True:
                    self.audible_until = now + self.lead + self.CHUNK_S
                self.echo.append((now + self.lead, b))

    def close(self):
        self.alive = False
        if self.mode == "file":
            time.sleep(0.05)
            self.wav.close()
        else:
            self.proc.kill()


class StationInput(BaseInputTransport):
    """Captures 16 kHz audio from local ALSA, SSH-bridged Yandex Station, or a test WAV file."""

    def __init__(self, params, mode: str, device: str, path: str, speaker_ref):
        super().__init__(params)
        self.mode = mode
        self.device = device
        self.path = path
        self._task = None
        self._proc = None
        self.spk = speaker_ref
        self.echo_delay = float(os.environ.get("SIM_ECHO_DELAY", "0.3"))
        self.echo_gain = float(os.environ.get("SIM_ECHO_GAIN", "0"))

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._task = self.create_task(self._file() if self.mode == "file" else self._alsa())

    async def _push(self, b: bytes):
        await self.push_audio_frame(InputAudioRawFrame(audio=b, sample_rate=SR_IN, num_channels=1))

    async def _alsa(self):
        nch, pick = 1, None
        mic_ch = os.environ.get("MIC_CHANNELS", "").strip()
        if mic_ch:
            total, cols = mic_ch.split(":")
            nch = int(total)
            pick = [int(c) for c in cols.split(",")]
        hpf = float(os.environ.get("IN_HPF", "0") or 0)
        gain = float(os.environ.get("IN_GAIN", "1") or 1)
        aec_ref_env = os.environ.get("AEC_REF_CHANNEL", "").strip()
        aec_ref = int(aec_ref_env) if aec_ref_env != "" else None
        aec = None
        if aec_ref is not None:
            aec = Aec(SR_IN)
            hpf = 0

        proc_in = bool(hpf or pick or gain != 1 or aec)
        sos = zi = None
        if proc_in:
            import numpy as np
            from scipy.signal import butter, sosfilt, sosfilt_zi

            if hpf:
                sos = butter(4, hpf, "highpass", fs=SR_IN, output="sos")
                zi = sosfilt_zi(sos) * 0

        self._proc = await asyncio.create_subprocess_exec(
            *remote_cmd(
                [
                    "arecord",
                    "-q",
                    "-D",
                    self.device,
                    "-f",
                    "S16_LE",
                    "-r",
                    str(SR_IN),
                    "-c",
                    str(nch),
                    "-t",
                    "raw",
                ]
            ),
            stdout=asyncio.subprocess.PIPE,
        )
        n = SR_IN // 50 * 2 * nch  # 20 ms
        while True:
            b = await self._proc.stdout.readexactly(n)
            if proc_in:
                x = np.frombuffer(b, "<i2").astype(np.float32)
                if aec is not None:
                    y = x.reshape(-1, nch)
                    ref = y[:, aec_ref].astype("<i2")
                    mic = y[:, pick].mean(axis=1).astype("<i2") if pick else y[:, 0].astype("<i2")
                    h = len(mic) // 2
                    clean = aec.process(mic[:h].tobytes(), ref[:h].tobytes()) + aec.process(
                        mic[h:].tobytes(), ref[h:].tobytes()
                    )
                    x = np.frombuffer(clean, "<i2").astype(np.float32)
                elif pick:
                    x = x.reshape(-1, nch)[:, pick].mean(axis=1)
                if sos is not None:
                    x, zi = sosfilt(sos, x, zi=zi)
                b = np.clip(x * gain, -32768, 32767).astype("<i2").tobytes()
            await self._push(b)

    def _mix_echo(self, b: bytes, t_end: float) -> bytes:
        import numpy as np

        spk = self.spk()
        if not spk or not self.echo_gain:
            return b
        x = np.frombuffer(b, "<i2").astype(np.float32)
        n = len(x)
        t_start = t_end - n / SR_IN
        acc = np.zeros(n, np.float32)
        sr = spk.sr
        for t, pcm in list(spk.echo):
            t += self.echo_delay
            dur = len(pcm) / 2 / sr
            if t + dur <= t_start or t >= t_end:
                continue
            y = np.frombuffer(pcm, "<i2").astype(np.float32)
            y16 = np.interp(np.arange(0, len(y), sr / SR_IN), np.arange(len(y)), y)
            off = int(round((t - t_start) * SR_IN))
            lo, hi = max(0, off), min(n, off + len(y16))
            if hi > lo:
                acc[lo:hi] += y16[lo - off : hi - off]
        return np.clip(x + acc * self.echo_gain, -32768, 32767).astype("<i2").tobytes()

    async def _file(self):
        with wave.open(self.path) as w:
            assert (
                w.getframerate() == SR_IN and w.getnchannels() == 1 and w.getsampwidth() == 2
            ), "Expected 16 kHz mono 16-bit WAV file"
            data = w.readframes(w.getnframes())
        n = SR_IN // 50 * 2
        t0 = time.monotonic()
        i = 0
        TIMINGS["in_start"] = time.time()
        log("file input start:", self.path, f"{len(data) / 2 / SR_IN:.2f}s")
        while True:
            b = data[i : i + n] if i < len(data) else b""
            b = b + b"\x00" * (n - len(b))
            i += n
            await self._push(self._mix_echo(b, t0 + (i / n) * 0.02))
            dt = t0 + (i / n) * 0.02 - time.monotonic()
            if dt > 0:
                await asyncio.sleep(dt)

    async def stop(self, frame):
        await super().stop(frame)
        await self._kill()

    async def cancel(self, frame):
        await super().cancel(frame)
        await self._kill()

    async def _kill(self):
        if self._task:
            await self.cancel_task(self._task)
            self._task = None
        if self._proc and self._proc.returncode is None:
            self._proc.kill()


class StationOutput(BaseOutputTransport):
    """Drives `Speaker` from Pipecat output frames and logs TTS delivery metrics."""

    def __init__(self, params, mode: str, device: str, path: str):
        super().__init__(params)
        self.mode = mode
        self.device = device
        self.path = path
        self.spk = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        if self.spk is None:
            self.spk = Speaker(self.mode, self.device, self.path, self.sample_rate)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if "first_audio" not in TIMINGS and isinstance(frame, TTSAudioRawFrame) and any(frame.audio):
            TIMINGS["first_audio"] = time.time() + self.spk.queued_s() + self.spk.lead
            log("first sound out")
        if isinstance(frame, TTSAudioRawFrame) and any(frame.audio):
            now = time.time()
            if now - getattr(self, "_last_tts", 0) > 1.5:
                self._tts_report()
                log(f"sound start in {self.spk.queued_s() + self.spk.lead:.2f}s")
                STATE["sound_at"] = time.monotonic() + self.spk.queued_s() + self.spk.lead
                self._b0 = now
                self._baudio = 0.0
                self._blag = 0.0
                self._bseams = []
            elif now - self._last_tts > 0.15:
                self._bseams.append(round(now - self._last_tts, 2))
            self._baudio += len(frame.audio) / 2 / self.sample_rate
            self._blag = max(self._blag, (now - self._b0) - self._baudio)
            self._last_tts = now
            h = getattr(self, "_rep_h", None)
            if h:
                h.cancel()
            self._rep_h = asyncio.get_running_loop().call_later(1.6, self._tts_report)

        self.spk.put(frame.audio, speech=isinstance(frame, TTSAudioRawFrame))
        while self.spk.queued_s() > OUT_AHEAD_S:
            await asyncio.sleep(0.01)
        return True

    def _tts_report(self):
        if getattr(self, "_b0", None) is None or not self._baudio:
            return
        wall = self._last_tts - self._b0
        log(
            f"tts delivery: {self._baudio:.1f}s audio in {wall:.1f}s "
            f"({self._baudio / max(wall, 0.01):.1f}x realtime), "
            f"worst lag {self._blag:.2f}s, pauses >150ms: {self._bseams[:12]}"
        )
        self._b0 = None

    async def process_frame(self, frame, direction):
        if isinstance(frame, InterruptionFrame) and self.spk:
            self.spk.flush()
        await super().process_frame(frame, direction)

    async def stop(self, frame):
        await super().stop(frame)
        if self.spk:
            self.spk.close()

    async def cancel(self, frame):
        await super().cancel(frame)
        if self.spk:
            self.spk.close()


class StationTransport(BaseTransport):
    def __init__(self, params):
        super().__init__()
        self._out = StationOutput(
            params,
            os.environ.get("AUDIO_OUT", "alsa"),
            os.environ.get("AUDIO_SPK", "default"),
            os.environ.get("AUDIO_OUT_FILE", os.path.join(DATA_DIR, "out.wav")),
        )
        self._in = StationInput(
            params,
            os.environ.get("AUDIO_IN", "alsa"),
            os.environ.get("AUDIO_MIC", "default"),
            os.environ.get("AUDIO_IN_FILE", ""),
            lambda: self._out.spk,
        )

    def input(self):
        return self._in

    def output(self):
        return self._out


# ---------------- Wake-word gate ----------------
class WakeGate(FrameProcessor):
    """Offline Vosk wake-word gate keeping Deepgram idle until a wake word or button opens the dialog."""

    def __init__(self, speaker_ref):
        super().__init__()
        self.spk = speaker_ref
        self.muted = False
        SetLogLevel(-1)
        if not os.path.isdir(VOSK_MODEL_DIR):
            raise FileNotFoundError(
                f"Vosk model directory not found: {VOSK_MODEL_DIR}. "
                "Download vosk-model-small-ru-0.22 and set VOSK_MODEL_DIR."
            )
        self.model = VoskModel(VOSK_MODEL_DIR)
        self.rec = KaldiRecognizer(self.model, SR_IN)
        self.ring = collections.deque(maxlen=100)  # 2 s ring buffer (20 ms chunks)
        self.open = False
        self.deadline = 0.0
        self.bot_speaking = False
        self.close_after_answer = False
        self.first_utt = True
        self.tail = ""
        self.owner_only = os.environ.get("OWNER_ONLY", "0") == "1"
        self.last_words = 0.0
        self.stt_buf = collections.deque(maxlen=1500)  # 30 s audio sent to STT
        self.utt_start = None
        self.busy = False
        self.mic_off = False
        self.words_barge = False
        self.barged_at = -99.0

    def led(self):
        if STATION is None:
            return
        if self.mic_off:
            st = "mute"
        elif not self.open:
            st = "off"
        elif self.bot_speaking:
            st = "speaking"
        elif self.busy:
            st = "thinking"
        else:
            st = "listening"
        STATION.led(st)

    def touch(self, sec: float | None = None):
        if self.open:
            self.deadline = max(self.deadline, time.monotonic() + (sec or FOLLOWUP_S))

    def _open(self, txt: str):
        log("wake:", txt)
        self.open = True
        self.first_utt = True
        self.close_after_answer = False
        self.deadline = time.monotonic() + FIRST_TIMEOUT_S
        TIMINGS.setdefault("wake", time.time())
        self.led()
        if STATION is not None and os.environ.get("STATION_EARCON", "1") == "1":
            earcon = os.environ.get("STATION_EARCON_START", "/data/opt/sounds/spotter_start.wav")
            STATION.run(f"[ -f {shlex.quote(earcon)} ] && aplay -q -D default {shlex.quote(earcon)} &")

    def _close(self, why: str):
        if (
            STATION is not None
            and os.environ.get("STATION_EARCON", "1") == "1"
            and self.first_utt
            and why in ("silence", "button")
        ):
            earcon = os.environ.get("STATION_EARCON_CANCEL", "/data/opt/sounds/spotter_cancel.wav")
            STATION.run(f"[ -f {shlex.quote(earcon)} ] && aplay -q -D default {shlex.quote(earcon)} &")
        log("dialog closed:", why)
        self.open = False
        self.rec = KaldiRecognizer(self.model, SR_IN)
        self.ring.clear()
        self.led()

    def _vclean(self, pcm: bytes) -> bytes:
        mode = VOSK_CLEAN
        if mode == "off":
            return pcm
        if not hasattr(self, "_cl"):
            self._cl = Clean(
                agc="agc" in mode,
                denoise="rnnoise" in mode,
                quiet=int(os.environ.get("VOSK_QUIET", "40")),
            )
        return self._cl.process(pcm)

    def _barge_listen(self, pcm: bytes) -> str:
        """Two staggered 3-second Vosk windows (1.5 s offset) so a wake word never gets stuck in a long utterance."""
        heard = []
        for st in self.brecs:
            st[1] += 1
            if st[1] <= 0:
                continue
            r = st[0]
            if r.AcceptWaveform(pcm):
                t = json.loads(r.Result()).get("text", "")
            else:
                t = json.loads(r.PartialResult()).get("partial", "")
            if st[1] >= 150 and not WAKE_RE.search(t):
                t = json.loads(r.FinalResult()).get("text", "")
                st[0] = KaldiRecognizer(self.model, SR_IN)
                st[1] = 0
            heard.append(t)
        return " | ".join(heard)

    def _duck_check(self, pcm: bytes):
        if not hasattr(self, "_vad"):
            self._vad = SileroVADAnalyzer()
            self._vad.set_sample_rate(SR_IN)
            self._vbuf = b""
        self._vbuf += pcm
        while len(self._vbuf) >= 1024:
            chunk, self._vbuf = self._vbuf[:1024], self._vbuf[1024:]
            c = self._vad.voice_confidence(chunk)
            spk = self.spk()
            if c > DUCK_VAD and spk is not None:
                if time.monotonic() > spk.duck_until:
                    log(f"duck music (voice {c:.2f})")
                spk.duck = DUCK_LEVEL
                spk.duck_until = time.monotonic() + 2.5

    def audible(self) -> bool:
        spk = self.spk()
        if time.monotonic() - self.barged_at < 0.8:
            return False
        return spk is not None and time.monotonic() < spk.audible_until + MUTE_TAIL_S

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            if self.mic_off:
                return
            if music_on(self) and DUCK_VAD < 1.0:
                self._duck_check(frame.audio)

            if self.open:
                if self.audible():
                    if not self.muted:
                        self.muted = True
                        self.brecs = [
                            [KaldiRecognizer(self.model, SR_IN), 0],
                            [KaldiRecognizer(self.model, SR_IN), -75],
                        ]
                        self.ring.clear()
                    self.touch()
                    self.ring.append(frame)
                    txt = self._barge_listen(self._vclean(frame.audio))
                    if WAKE_RE.search(txt) and not await owner_ok(
                        b"".join(f.audio for f in list(self.ring)[-75:]), f"name {txt[-30:]!r}"
                    ):
                        self.brecs = [
                            [KaldiRecognizer(self.model, SR_IN), 0],
                            [KaldiRecognizer(self.model, SR_IN), -75],
                        ]
                    elif WAKE_RE.search(txt):
                        log("barge-in by wake word:", txt)
                        if PLAYER is not None:
                            PLAYER.stop()
                        spk = self.spk()
                        if spk:
                            spk.drop_until = time.monotonic() + 0.8
                            spk.flush()
                            spk.audible_until = 0.0
                        self.barged_at = time.monotonic()
                        self.bot_speaking = False
                        self.muted = False
                        self.first_utt = True
                        await self.broadcast_interruption()
                        for f in list(self.ring):
                            await self.push_frame(f, direction)
                        self.ring.clear()
                        self.rec = KaldiRecognizer(self.model, SR_IN)
                    return

                if self.muted:
                    self.muted = False
                    self.ring.clear()
                    self.rec = KaldiRecognizer(self.model, SR_IN)

                spk = self.spk()
                if self.busy or self.bot_speaking or (spk is not None and time.monotonic() < spk.audible_until):
                    self.touch()
                if self.busy or time.monotonic() <= self.deadline:
                    self.stt_buf.append((time.monotonic(), frame.audio))
                    await self.push_frame(frame, direction)
                    return
                self._close("silence")

            # Dialog closed: listen locally with Vosk.
            self.ring.append(frame)
            r = self.rec
            if r.AcceptWaveform(self._vclean(frame.audio)):
                fin = json.loads(r.Result()).get("text", "")
                txt = (self.tail + " " + fin).strip()
                if fin and not WAKE_RE.search(txt):
                    log("vosk miss:", fin)
                if fin:
                    self.tail = " ".join(fin.split()[-2:])
            else:
                txt = (self.tail + " " + json.loads(r.PartialResult()).get("partial", "")).strip()

            spk = self.spk()
            sounding = (spk is not None and time.monotonic() < spk.audible_until + 0.5) or (
                PLAYER is not None and PLAYER.playing()
            )
            if sounding and STATION is not None and not WAKE_RE.search(txt) and SPOKEN_VOL.search(txt):
                up = bool(re.search(r"громч|прибав", txt))
                log("volume without wake word while sounding:", txt)
                self.tail = ""
                self.rec = KaldiRecognizer(self.model, SR_IN)
                await station_volume("10%+" if up else "10%-", self)
                return
            if sounding and SPOKEN_STOP.search(txt) and not WAKE_RE.search(txt):
                log("stop without wake word while sounding:", txt)
                if PLAYER is not None:
                    PLAYER.stop()
                if spk:
                    spk.drop_until = time.monotonic() + 0.8
                    spk.flush()
                    spk.audible_until = 0.0
                await self.broadcast_interruption()
                self.tail = ""
                self.rec = KaldiRecognizer(self.model, SR_IN)
                return
            if WAKE_RE.search(txt):
                self.tail = ""
                self._open(txt)
                for f in list(self.ring):
                    self.stt_buf.append((time.monotonic(), f.audio))
                    await self.push_frame(f, direction)
                self.ring.clear()
            return

        if isinstance(frame, BotStartedSpeakingFrame):
            self.bot_speaking = True
            self.led()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.bot_speaking = False
            self.touch()
            self.led()
            if self.close_after_answer and self.open:
                self._close("bye")
        await self.push_frame(frame, direction)


# ---------------- Echo filter, voice commands & speaker check ----------------
def _stems(t: str) -> list[str]:
    return [w[:5] for w in re.findall(r"[а-яёa-z0-9]+", t.lower()) if len(w) >= 3 or w.isdigit()]


def strict_echo(heard: str, said: str) -> bool:
    """Detect contiguous stem overlap matching the assistant's own speech (for always-listen AEC mode)."""
    if WAKE_RE.search(heard) or "?" in heard:
        return False
    h = [w[:5] for w in re.findall(r"[а-яёa-z0-9]+", heard.lower())]
    if len(h) < 3:
        return False
    s = [w[:5] for w in re.findall(r"[а-яёa-z0-9]+", said.lower())]
    best = 0
    for i in range(len(s)):
        for j in range(len(h)):
            k = 0
            while j + k < len(h) and i + k < len(s) and s[i + k] == h[j + k]:
                k += 1
            if k > best:
                best = k
    return best >= float(os.environ.get("STRICT_ECHO_RATIO", "0.6")) * len(h)


def is_echo(heard: str, said: str) -> bool:
    h = _stems(heard)
    if not h:
        return True
    sv = set(_stems(said))
    if len(h) == 1:
        if (
            WAKE_RE.search(heard)
            or h[0].isdigit()
            or re.match(r"(стоп|хвати|подож|погод|тихо|замол|нет|слуша|да\b|ага|угу)", h[0])
        ):
            return False
        return h[0] in sv
    return sum(w in sv for w in h) / len(h) >= 0.5


def recent_pcm(gate: WakeGate, sec: float) -> bytes:
    t0 = time.monotonic() - sec
    return b"".join(b for t, b in list(gate.stt_buf) if t >= t0)


def _is_owner_sync(pcm: bytes) -> tuple[bool, float | None]:
    try:
        from .speaker import is_owner

        return is_owner(pcm)
    except Exception as e:
        log("owner check error:", e)
        return True, None


async def owner_ok(pcm: bytes, what: str) -> bool:
    if os.environ.get("OWNER_BARGE", "0") != "1":
        return True
    ok, score = await asyncio.to_thread(_is_owner_sync, pcm)
    if not ok:
        log(f"barge ignored: not owner, score {score:.2f} ({what})")
    elif score is not None:
        log(f"owner confirmed, score {score:.2f} ({what})")
    return ok


def barge_reason(text: str) -> str | None:
    if WAKE_RE.search(text):
        return "name"
    if BARGE_STOP.search(text):
        return "stop word"
    words = [w for w in re.findall(r"[а-яёa-z0-9]+", text.lower()) if w not in BARGE_FILLER]
    return "words" if len(words) >= 2 else None


def music_on(gate: WakeGate) -> bool:
    spk = gate.spk()
    return (PLAYER is not None and PLAYER.playing()) or (
        spk is not None and time.monotonic() < spk.music_until + 0.5
    )


class EchoFilter(FrameProcessor):
    """Filters residual speaker echo, intercepts direct voice commands, and drives words-based barge-in."""

    def __init__(self, gate: WakeGate, brain_proc):
        super().__init__()
        self.gate = gate
        self.brain = brain_proc

    async def _command_only(self, frame) -> bool:
        clean_text = WAKE_RE.sub(" ", frame.text.lower())
        lvl = VOL_LEVEL.search(clean_text)
        if lvl:
            if isinstance(frame, TranscriptionFrame):
                n = WORDNUM.get(lvl.group(1), lvl.group(1))
                if str(n).isdigit():
                    val = int(n)
                    pct = val * 10 if val <= 10 else min(val, 100)
                    await station_volume(f"{pct}%", self.gate)
                    log(f"volume level by voice: {frame.text!r} -> {pct}%")
                    self.gate.touch()
            return True

        words = [w for w in re.findall(r"[а-яё]+", clean_text) if w not in BARGE_FILLER]
        if not words:
            return False

        if any(PURE_VOL_UP.fullmatch(w) or PURE_VOL_DOWN.fullmatch(w) for w in words) and all(
            PURE_VOL_UP.fullmatch(w) or PURE_VOL_DOWN.fullmatch(w) or PURE_VOL_ANY.fullmatch(w) for w in words
        ):
            if isinstance(frame, TranscriptionFrame):
                up = sum(bool(PURE_VOL_UP.fullmatch(w)) for w in words) >= sum(
                    bool(PURE_VOL_DOWN.fullmatch(w)) for w in words
                )
                step = "20%" if any(w in ("сильно", "намного", "гораздо", "много") for w in words) else "10%"
                await station_volume(step + ("+" if up else "-"), self.gate)
                log(f"volume by voice ({'up' if up else 'down'} {step}): {frame.text!r}")
                self.gate.touch()
            return True

        if all(PURE_END.fullmatch(w) for w in words):
            kind = "end"
        elif all(PURE_END.fullmatch(w) or PURE_WAIT.fullmatch(w) for w in words):
            kind = "wait"
        else:
            return False

        if not isinstance(frame, TranscriptionFrame):
            return True
        log(f"command without answer ({kind}): {frame.text!r}")
        if PLAYER is not None and PLAYER.playing():
            PLAYER.stop()
        spk = self.gate.spk()
        if spk:
            spk.drop_until = time.monotonic() + 0.8
            spk.flush()
            spk.audible_until = 0.0
        await self.broadcast_interruption()
        if kind == "end" and self.gate.open:
            self.gate._close("stop command")
        else:
            self.gate.touch(FIRST_TIMEOUT_S)
        return True

    async def _words_barge(self, frame, spk) -> bool:
        now = time.monotonic()
        snd = STATE.get("sound_at", 0.0)
        speaking = spk is not None and now < spk.audible_until and now > snd + MERGE_WINDOW_S
        if not speaking:
            return True
        kind = "final" if isinstance(frame, TranscriptionFrame) else "interim"
        ref = set(_stems(self.brain.prev_said + " " + self.brain.said))
        words = re.findall(r"[а-яёa-z0-9]+", frame.text.lower())
        rest_w = [w for w in words if not (len(w) >= 3 and w[:5] in ref)]
        rest = " ".join(rest_w)
        why = barge_reason(rest)
        if why == "words":
            content = [w for w in words if len(w) >= 3 and w not in BARGE_FILLER]
            new = [w for w in rest_w if len(w) >= 3 and w not in BARGE_FILLER]
            if len(new) < 2 or len(new) * 2 <= len(content):
                why = None
        if not why:
            if getattr(self, "_last_ignored", "") != frame.text:
                self._last_ignored = frame.text
                log(f"not a barge-in ({kind}): {frame.text!r}")
            return False
        pcm = recent_pcm(self.gate, 1.8)
        if not await owner_ok(pcm, f"barge {why}: {rest!r}"):
            return False
        log(f"barge-in by {why} ({kind}): {frame.text!r} -> {rest!r}")
        self.gate.barged_at = now
        await self.broadcast_interruption()
        if spk is not None:
            spk.flush()
            spk.audible_until = 0.0
        return True

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if (
            STATION is not None
            and isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame))
            and frame.text.strip()
            and await self._command_only(frame)
        ):
            return

        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)) and frame.text.strip() and music_on(self.gate):
            t = frame.text
            spk = self.gate.spk()
            if spk is not None and PLAYER is not None and PLAYER.playing():
                if time.monotonic() > spk.duck_until:
                    log("duck music (words):", t[:40])
                spk.duck = DUCK_LEVEL
                spk.duck_until = time.monotonic() + 3.0
            if (STOP_WORDS.search(t) or WAKE_RE.search(t)) and not await owner_ok(
                recent_pcm(self.gate, 1.8), f"music stop {t[:30]!r}"
            ):
                return
            if STOP_WORDS.search(t) or WAKE_RE.search(t):
                if PLAYER is not None and PLAYER.playing():
                    log("music stopped by voice:", t)
                    PLAYER.stop()
                rest = NAME_PREFIX_RE.sub("", STOP_WORDS.sub("", t)).strip(" ,.!?")
                if isinstance(frame, TranscriptionFrame) and WAKE_RE.search(t) and len(rest.split()) >= 2:
                    pass
                else:
                    return
            else:
                if isinstance(frame, TranscriptionFrame):
                    log("music: ignored", t[:80])
                return

        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)) and frame.text.strip():
            spk = self.gate.spk()
            recent = self.gate.audible() or (spk is not None and time.monotonic() < spk.audible_until + 3.0)
            ref = self.brain.prev_said + " " + self.brain.said
            named = time.monotonic() - self.gate.barged_at < 4.0 and WAKE_RE.search(frame.text)
            speaking_now = self.gate.words_barge and (
                (spk is not None and time.monotonic() < spk.audible_until) or self.brain.task is not None
            )
            if self.gate.words_barge:
                if recent and not speaking_now and strict_echo(frame.text, ref):
                    if isinstance(frame, TranscriptionFrame):
                        log("echo ignored (strict):", frame.text)
                    return
            elif recent and not named and ref.strip() and is_echo(frame.text, ref):
                if isinstance(frame, TranscriptionFrame):
                    log("echo ignored:", frame.text)
                return

            if self.gate.words_barge and not await self._words_barge(frame, spk):
                return

            self.gate.touch()
            self.gate.last_words = time.monotonic()
            if self.gate.utt_start is None:
                self.gate.utt_start = time.monotonic() - 1.2
            if isinstance(frame, TranscriptionFrame):
                TIMINGS["stt_final"] = time.time()
                log("stt:", frame.text)

        await self.push_frame(frame, direction)


def save_sample(gate: WakeGate, text: str) -> bytes | None:
    """Optionally save user utterance WAV + transcript for speaker enrollment."""
    st = gate.utt_start
    gate.utt_start = None
    if st is None:
        return None
    pcm = b"".join(b for t, b in list(gate.stt_buf) if t >= st)
    if len(pcm) < SR_IN * 2 * 0.5:
        return None
    pcm = pcm[-SR_IN * 2 * 15 :]
    if os.environ.get("SAVE_SAMPLES", "0") != "1":
        return pcm
    if shutil.disk_usage("/").free < 2 * 1024**3:
        return pcm
    os.makedirs(SAMPLES_DIR, mode=0o700, exist_ok=True)
    base = os.path.join(SAMPLES_DIR, f"{datetime.datetime.now():%Y%m%d-%H%M%S}")
    old_umask = os.umask(0o177)
    try:
        with wave.open(base + ".wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR_IN)
            w.writeframes(pcm)
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
    finally:
        os.umask(old_umask)

    files = sorted(x for x in os.listdir(SAMPLES_DIR) if x.endswith(".wav"))
    size = sum(os.path.getsize(os.path.join(SAMPLES_DIR, x)) for x in os.listdir(SAMPLES_DIR))
    while files and (len(files) > SAMPLES_MAX or size > SAMPLES_MAX_BYTES):
        x = files.pop(0)
        for ext in (".wav", ".txt"):
            fp = os.path.join(SAMPLES_DIR, x[:-4] + ext)
            try:
                size -= os.path.getsize(fp)
                os.unlink(fp)
            except FileNotFoundError:
                pass
    log(f"sample saved {os.path.basename(base)}.wav {len(pcm) / 2 / SR_IN:.1f}s")
    return pcm


# ---------------- Local/stream audio player via Unix control socket ----------------
class Player:
    """Decodes local audio files or HTTP streams via PyAV and plays them through `Speaker`."""

    def __init__(self, out: StationOutput, gate: WakeGate):
        self.out = out
        self.gate = gate
        self.task = None
        self.paused = False
        self.volume = float(os.environ.get("PLAY_VOLUME", "0.4"))
        self.src = None
        self.stop_flag = threading.Event()

    def playing(self) -> bool:
        return self.task is not None and not self.task.done()

    def start(self, src: str):
        self.stop(quiet=True)
        self.src = src
        self.paused = False
        self.stop_flag = threading.Event()
        self.task = asyncio.get_running_loop().create_task(self._run(src, self.stop_flag))
        log("player: queued", src)

    def stop(self, quiet: bool = False) -> bool:
        was = self.playing()
        self.stop_flag.set()
        if self.task:
            self.task.cancel()
            self.task = None
        spk = self.out.spk
        if was and spk:
            spk.flush()
        if was and not quiet:
            log("player: stopped")
        return was

    async def _run(self, src: str, stop_flag: threading.Event):
        import queue as _queue

        import av
        import numpy as np

        q: _queue.Queue = _queue.Queue(maxsize=50)

        def put(x):
            while not stop_flag.is_set():
                try:
                    q.put(x, timeout=0.3)
                    return True
                except _queue.Full:
                    pass
            return False

        def decode():
            try:
                if src.startswith("https://"):
                    import requests

                    r = requests.get(src, stream=True, timeout=10)
                    r.raise_for_status()
                    r.raw.decode_content = True
                    c = av.open(r.raw, timeout=10)
                else:
                    c = av.open(src, timeout=10)
                rs = av.AudioResampler(format="s16", layout="mono", rate=SR_OUT)
                for fr in c.decode(audio=0):
                    if stop_flag.is_set():
                        break
                    for o in rs.resample(fr):
                        if not put(o.to_ndarray().tobytes()):
                            break
                c.close()
            except Exception as e:
                log("player: decode error:", type(e).__name__, str(e)[:120])
            put(None)

        try:
            quiet_since = None
            while True:
                busy = self.gate.busy or (
                    self.out.spk
                    and (self.out.spk.queued_s() > 0 or time.monotonic() < self.out.spk.audible_until + 0.3)
                )
                if busy:
                    quiet_since = None
                elif quiet_since is None:
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since > 1.5:
                    break
                await asyncio.sleep(0.1)

            threading.Thread(target=decode, daemon=True).start()
            log("player: start", src, "volume", self.volume)
            while True:
                b = await asyncio.to_thread(q.get)
                if b is None:
                    break
                while self.paused:
                    await asyncio.sleep(0.1)
                spk = self.out.spk
                while spk.queued_s() > 1.0:
                    await asyncio.sleep(0.05)
                if self.volume != 1.0:
                    b = (
                        (np.frombuffer(b, "<i2").astype(np.float32) * self.volume)
                        .clip(-32768, 32767)
                        .astype("<i2")
                        .tobytes()
                    )
                spk.put(b, speech="music")
                self.gate.touch()
            log("player: finished", src)
        except asyncio.CancelledError:
            stop_flag.set()
            raise

    async def serve(self):
        os.makedirs(os.path.dirname(os.path.abspath(CONTROL_SOCK)), mode=0o700, exist_ok=True)
        try:
            os.unlink(CONTROL_SOCK)
        except FileNotFoundError:
            pass

        async def handle(reader, writer):
            try:
                req = json.loads((await reader.readline()).decode() or "{}")
                cmd = req.get("cmd")
                res = {"ok": True}
                if cmd == "play":
                    self.start(req["src"])
                elif cmd == "stop":
                    res["was_playing"] = self.stop()
                elif cmd == "pause":
                    self.paused = True
                elif cmd == "resume":
                    self.paused = False
                elif cmd == "volume":
                    self.volume = max(0.0, min(1.5, float(req["value"])))
                elif cmd != "status":
                    res = {"ok": False, "error": "unknown command"}
                res.update(
                    playing=self.playing(),
                    paused=self.paused,
                    volume=self.volume,
                    src=self.src if self.playing() else None,
                    out_bytes=getattr(self.out.spk, "bytes_out", None),
                )
            except Exception as e:
                res = {"ok": False, "error": str(e)}
            writer.write((json.dumps(res, ensure_ascii=False) + "\n").encode())
            await writer.drain()
            writer.close()

        srv = await asyncio.start_unix_server(handle, path=CONTROL_SOCK)
        os.chmod(CONTROL_SOCK, 0o600)
        log("control socket:", CONTROL_SOCK)
        async with srv:
            await srv.serve_forever()


# ---------------- Pluggable Brain processor ----------------
class BrainLLM(FrameProcessor):
    """Bridges Pipecat context frames to the configured brain (`make_brain`)."""

    def __init__(self, gate: WakeGate):
        super().__init__()
        self.gate = gate
        self.brain = None
        self.gen = 0
        self.task = None
        self.said = ""
        self.prev_said = ""
        self.spoke_at = 0.0
        self.in_brain = False
        self.watermark = 0
        self.pending_upto = 0
        self.wm_pending = None
        self.bye_gen = None
        self.whisper = False
        self.reports = None

    def _ensure_brain(self):
        if self.brain is None:
            self.brain = make_brain(log=log)
            if getattr(self.brain, "spontaneous", False):
                self.reports = asyncio.Queue()
                self.create_task(self._speak_reports())
                loop = asyncio.get_running_loop()
                threading.Thread(
                    target=self._watch_reports, args=(self.brain, loop), daemon=True
                ).start()
        return self.brain

    def _merge_ok(self) -> bool:
        if self.task is None and time.monotonic() - getattr(self, "turn_t0", 0.0) > 30.0:
            return False
        snd = STATE.get("sound_at", 0.0)
        if snd <= getattr(self, "turn_t0", 0.0):
            return self.task is not None
        return time.monotonic() < snd + MERGE_WINDOW_S

    async def _stop_turn(self):
        if self.task:
            self.gen += 1
            if self.in_brain and self.brain is not None:
                await asyncio.to_thread(self.brain.cancel)
            await self.cancel_task(self.task)
            self.task = None

    async def _ticks(self):
        if os.environ.get("THINKING_TICKS", "1") != "1":
            return
        await asyncio.sleep(0.8)
        while True:
            await self.push_frame(OutputAudioRawFrame(audio=TICK, sample_rate=SR_OUT, num_channels=1))
            await asyncio.sleep(1.0)

    def _watch_reports(self, brain, loop):
        while True:
            g = brain.spontaneous_turn(1.0)
            if g is None:
                continue
            try:
                sents = list(g)
            except Exception as e:
                log("report error:", e)
                continue
            if sents:
                log("report ready:", " ".join(sents)[:120])
                loop.call_soon_threadsafe(self.reports.put_nowait, sents)

    async def _speak_reports(self):
        while True:
            sents = await self.reports.get()
            while True:
                quiet = (
                    self.task is None
                    and not self.gate.busy
                    and not self.gate.audible()
                    and not music_on(self.gate)
                    and not self.gate.bot_speaking
                    and (self.gate.spk() is None or self.gate.spk().queued_s() == 0)
                    and time.monotonic() - self.gate.last_words > 2.0
                )
                if quiet:
                    break
                await asyncio.sleep(0.2)
            g = self.gate
            if not g.open:
                g.open = True
                g.first_utt = False
                g.close_after_answer = False
            g.touch(FOLLOWUP_S)
            self._ensure_brain()
            self.gen += 1
            self.bye_gen = None
            self.task = self.create_task(self._answer("[доклад помощника]", self.gen, prepared=sents))

    async def _owner_turn(self, text: str) -> bool:
        st = self.gate.utt_start
        pcm = (
            b"".join(b for t, b in list(self.gate.stt_buf) if st is not None and t >= st)
            if st is not None
            else recent_pcm(self.gate, 3.0)
        )
        ok, score = await asyncio.to_thread(_is_owner_sync, pcm)
        if score is None:
            return True
        if not ok:
            log(f"ignored: not owner, score {score:.2f}: {text[:80]!r}")
            self.gate.utt_start = None
            return False
        log(f"owner confirmed, score {score:.2f} (turn)")
        return True

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            if getattr(frame, "speculation", False):
                return
            msgs = frame.context.get_messages()
            parts = []
            merge = self._merge_ok()
            if self.wm_pending is not None and not merge:
                self.watermark = self.wm_pending
            self.wm_pending = None
            for m in msgs[self.watermark :]:
                if m.get("role") != "user":
                    continue
                c = m.get("content")
                parts.append(
                    c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
                )
            self.pending_upto = len(msgs)
            text = NAME_PREFIX_RE.sub("", " ".join(parts)).strip()
            last = None
            if self.gate.words_barge:
                text = re.sub(r"\s+", " ", WAKE_RE.sub(" ", text)).strip(" ,.!?") or text
            else:
                for last in WAKE_RE.finditer(text):
                    pass
            if last and text[last.end() :].strip(" ,.!?"):
                if last.start() > 0:
                    log("dropped pre-wake speech:", text[: last.start()])
                text = text[last.end() :].strip(" ,.!?")
            if self.gate.first_utt:
                mm = WAKE_RE.search(text)
                if mm:
                    text = text[mm.end() :].strip(" ,.!?")
                if not text:
                    log("only wake word heard, waiting for request")
                    return
                self.gate.first_utt = False
            if not text.strip():
                return
            if self.gate.owner_only and not await self._owner_turn(text):
                self.watermark = self.pending_upto
                return
            if merge and self.watermark < len(msgs) - 1:
                log("merged continuation:", text)
                if STATE.get("sound_at", 0.0) > getattr(self, "turn_t0", 0.0):
                    await self.broadcast_interruption()
            await self._stop_turn()
            self._ensure_brain()
            self.gen += 1
            self.bye_gen = self.gen if BYE_RE.search(text) else None
            self.task = self.create_task(self._answer(text, self.gen))
            return

        if isinstance(frame, InterruptionFrame):
            if self.task:
                log("barge-in -> brain.cancel()")
            await self._stop_turn()
        await self.push_frame(frame, direction)

    async def _answer(self, text: str, gen: int, prepared=None):
        if prepared is None and DANGLING_RE.search(text):
            log("dangling phrase, waiting for continuation:", text)
            await asyncio.sleep(DANGLING_WAIT_S)

        brain = self._ensure_brain()
        self.turn_t0 = time.monotonic()
        log("user:", text)
        t1 = time.time()
        TIMINGS["brain_start"] = t1

        if prepared is None:
            pcm = None
            try:
                pcm = save_sample(self.gate, text)
            except Exception as e:
                log("sample save error:", e)

            self.whisper = False
            if pcm and os.environ.get("WHISPER_ENABLED", "1") == "1":
                tf = await asyncio.to_thread(tonal_fraction, pcm)
                thr = float(os.environ.get("WHISPER_TONAL_THRESHOLD", "0.12"))
                self.whisper = tf is not None and tf < thr
                if tf is not None:
                    log(f"tonal {tf:.2f}" + (" -> whisper" if self.whisper else ""))
            spk = self.gate.spk()
            if spk is not None:
                spk.speech_gain = float(os.environ.get("WHISPER_GAIN", "0.75")) if self.whisper else 1.0
            if self.whisper:
                text = "[пользователь говорит шёпотом — ответь тихо, кратко и мягко, в 1-2 фразах] " + text

        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def run():
            try:
                if prepared is not None:
                    for s in prepared:
                        loop.call_soon_threadsafe(q.put_nowait, s)
                else:
                    for s in brain.ask(text, first_timeout=BRAIN_FIRST_TIMEOUT_S):
                        loop.call_soon_threadsafe(q.put_nowait, s)
            except Exception as e:
                loop.call_soon_threadsafe(q.put_nowait, e)
            loop.call_soon_threadsafe(q.put_nowait, None)

        self.in_brain = prepared is None
        if self.said:
            self.prev_said = self.said
        self.said = ""
        threading.Thread(target=run, daemon=True).start()
        self.gate.busy = True
        self.gate.led()
        await self.push_frame(LLMFullResponseStartFrame())
        out = []
        ticks = self.create_task(self._ticks())
        try:
            while True:
                s = await q.get()
                if ticks:
                    await self.cancel_task(ticks)
                    ticks = None
                if s is None:
                    break
                if gen != self.gen:
                    continue
                if isinstance(s, Exception):
                    log("brain error:", s)
                    if not out:
                        s = "Не получилось связаться с моделью. Попробуй ещё раз."
                    else:
                        break
                if not out:
                    TIMINGS.setdefault("first_sentence", time.time())
                    log(f"first sentence {time.time() - t1:.2f}s")
                    self.wm_pending = self.pending_upto
                if isinstance(s, str):
                    s = re.sub(r"(?m)^\s*([-*•]|\d+[.)])\s+", "", s)
                    s = re.sub(r"[*_#`]", "", s).strip()
                    if not s:
                        continue
                if self.whisper and isinstance(s, str):
                    s = "[whispering] " + re.sub(r"\[[^\]]{1,40}\]\s*", "", s).strip()
                out.append(s)
                self.said = " ".join(out)
                await self.push_frame(LLMTextFrame(s + " "))
                if (
                    MAX_SPOKEN_SENTENCES > 0
                    and prepared is None
                    and len(out) >= MAX_SPOKEN_SENTENCES
                    and not re.search(r"подробн", text or "", re.I)
                ):
                    tail = "Дальше расскажу, если скажешь «подробнее»."
                    out.append(tail)
                    self.said = " ".join(out)
                    await self.push_frame(LLMTextFrame(tail + " "))
                    log(f"cut reply after {MAX_SPOKEN_SENTENCES} sentences")
                    await asyncio.to_thread(brain.cancel)
                    break
        finally:
            if ticks:
                await self.cancel_task(ticks)
            self.gate.busy = False
            self.gate.led()
            if gen == self.gen:
                self.in_brain = False
            await self.push_frame(LLMFullResponseEndFrame())
            self.spoke_at = time.monotonic()
            log(f"assistant ({time.time() - t1:.2f}s):", " ".join(out))
            if gen == self.gen:
                self.task = None
                if self.bye_gen == gen:
                    self.gate.close_after_answer = True


class SeamFishWebSocket(FishAudioTTSService):
    """WebSocket Fish Audio TTS with optional proxy and 131072-sample seam click smoothing."""

    async def _websocket_connect(self, uri, **kw):
        if FISH_PROXY:
            kw.setdefault("proxy", FISH_PROXY)
        kw.setdefault("open_timeout", 4)
        for i in range(3):
            try:
                t = time.time()
                ws = await super()._websocket_connect(uri, **kw)
                log(f"fish ws connected {time.time() - t:.2f}s")
                return ws
            except Exception as e:
                log(f"fish ws connect try {i + 1} failed:", type(e).__name__, str(e)[:80])
                if i == 2:
                    raise
                await asyncio.sleep(0.3)

    async def append_to_audio_context(self, context_id, frame):
        if os.environ.get("SEAM_FIX", "1") == "1" and isinstance(frame, TTSAudioRawFrame):
            f = getattr(self, "_seam", None)
            if f is None or getattr(self, "_seam_ctx", None) != context_id:
                if f is not None:
                    tail = f.flush()
                    if tail and getattr(self, "_seam_ctx", None):
                        try:
                            await super().append_to_audio_context(
                                self._seam_ctx,
                                TTSAudioRawFrame(tail, frame.sample_rate, 1, context_id=self._seam_ctx),
                            )
                        except Exception:
                            pass
                self._seam = f = SeamFixer(frame.sample_rate)
                self._seam_ctx = context_id
            out = f.process(frame.audio)
            if not out:
                return
            frame = TTSAudioRawFrame(out, frame.sample_rate, 1, context_id=context_id)
        await super().append_to_audio_context(context_id, frame)


def make_tts():
    if not FISH_API_KEY:
        raise RuntimeError("FISH_AUDIO_API_KEY is not set")
    transport_mode = os.environ.get("FISH_TRANSPORT", "http").strip().lower()
    if transport_mode == "ws":
        return SeamFishWebSocket(
            api_key=FISH_API_KEY,
            sample_rate=SR_OUT,
            settings=FishAudioTTSService.Settings(
                voice=FISH_VOICE_ID, model=FISH_MODEL, latency="balanced"
            ),
        )
    temp_raw = os.environ.get("FISH_TEMPERATURE", "").strip()
    temp = float(temp_raw) if temp_raw else None
    return FishHttpTTS(
        api_key=FISH_API_KEY,
        voice=FISH_VOICE_ID,
        model=FISH_MODEL,
        sample_rate=SR_OUT,
        log=log,
        parallel=int(os.environ.get("FISH_PARALLEL", "2")),
        proxy=FISH_PROXY,
        temperature=temp,
        seam_fix=os.environ.get("SEAM_FIX", "1") == "1",
    )


def build_pipeline(transport: StationTransport):
    if not DEEPGRAM_API_KEY:
        raise RuntimeError("DEEPGRAM_API_KEY is not set")
    gate = WakeGate(lambda: transport.output().spk)
    extra_keyterms = [k.strip() for k in os.environ.get("DEEPGRAM_KEYTERMS", "").split(",") if k.strip()]
    keyterms = list(dict.fromkeys(WAKE_WORD_LIST + extra_keyterms))

    stt = DeepgramSTTService(
        api_key=DEEPGRAM_API_KEY,
        sample_rate=SR_IN,
        settings=DeepgramSTTService.Settings(
            model=os.environ.get("DEEPGRAM_MODEL", "nova-3"),
            language=os.environ.get("DEEPGRAM_LANGUAGE", "ru"),
            interim_results=True,
            smart_format=True,
            punctuate=True,
            endpointing=int(os.environ.get("ENDPOINTING_MS", "700")),
            utterance_end_ms=1000,
            keyterm=keyterms,
        ),
    )
    brain = BrainLLM(gate)
    echo = EchoFilter(gate, brain)

    barge = os.environ.get("BARGE_MODE", "webwords").strip().lower()
    if barge == "webwords":
        start = [
            MinWordsUserTurnStartStrategy(min_words=2, enable_interruptions=False),
            TranscriptionUserTurnStartStrategy(enable_interruptions=False),
        ]
    elif barge == "vad":
        start = [VADUserTurnStartStrategy(), TranscriptionUserTurnStartStrategy()]
    else:
        start = [MinWordsUserTurnStartStrategy(min_words=2), TranscriptionUserTurnStartStrategy()]

    ctx = LLMContext()
    agg = LLMContextAggregatorPair(
        ctx,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(stop_secs=float(os.environ.get("VAD_STOP_SECS", "0.6")))
            ),
            user_turn_strategies=UserTurnStrategies(start=start),
        ),
    )
    tts = make_tts()
    pipe = Pipeline([transport.input(), gate, stt, echo, agg.user(), brain, tts, transport.output(), agg.assistant()])
    return pipe, brain


async def station_volume(change: str, gate: WakeGate):
    """Adjust speaker volume via `bin/station-volume` and display level on LED ring."""
    out = await asyncio.to_thread(subprocess.run, [VOLUME_BIN, change], capture_output=True, text=True)
    if STATION is None:
        return
    try:
        STATION.led_level(int(out.stdout.strip().rstrip("%")))
    except ValueError:
        pass
    asyncio.get_running_loop().call_later(1.2, lambda: (setattr(STATION, "led_state", None), gate.led()))


async def station_button(gate: WakeGate, transport: StationTransport, code: int):
    """Handle physical and capacitive touch buttons on Yandex Station Lite."""
    log("station button:", code)
    if code in (KEY_VOLUP, KEY_VOLDOWN):
        await station_volume("10%+" if code == KEY_VOLUP else "10%-", gate)
    elif code == KEY_MUTE:
        gate.mic_off = not gate.mic_off
        log("mic off" if gate.mic_off else "mic on")
        if gate.mic_off and gate.open:
            gate._close("mic off")
        gate.led()
    elif code == KEY_VOICE:
        spk = transport.output().spk
        if PLAYER is not None and PLAYER.playing():
            PLAYER.stop()
        elif gate.open and (gate.bot_speaking or gate.audible() or gate.busy):
            if spk:
                spk.drop_until = time.monotonic() + 0.8
                spk.flush()
                spk.audible_until = 0.0
            gate.barged_at = time.monotonic()
            gate.bot_speaking = False
            gate.muted = False
            gate.first_utt = True
            await gate.broadcast_interruption()
            gate.deadline = time.monotonic() + FIRST_TIMEOUT_S
            gate.led()
        elif gate.open:
            gate._close("button")
        elif not gate.mic_off:
            gate._open("button")


async def main():
    global PLAYER, STATION
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUN_DIR, exist_ok=True)

    params = TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        audio_in_sample_rate=SR_IN,
        audio_out_sample_rate=SR_OUT,
    )
    transport = StationTransport(params)
    pipe, brain = build_pipeline(transport)
    task = PipelineTask(
        pipe,
        idle_timeout_secs=None,
        params=PipelineParams(
            audio_in_sample_rate=SR_IN,
            audio_out_sample_rate=SR_OUT,
            enable_metrics=True,
        ),
    )
    log(
        "ready, wake words:",
        ", ".join(WAKE_WORD_LIST),
        "; in =",
        os.environ.get("AUDIO_IN", "alsa"),
        "out =",
        os.environ.get("AUDIO_OUT", "alsa"),
    )

    PLAYER = Player(transport.output(), brain.gate)
    asyncio.get_running_loop().create_task(PLAYER.serve())

    if os.environ.get("STATION_ENABLED", "0") == "1":
        STATION = Station(remote_cmd, log=log)
        brain.gate.led()
        if os.environ.get("STATION_LISTEN_MODE", "always") == "always":
            brain.gate.words_barge = True
            brain.gate.audible = lambda: False
        loop = asyncio.get_running_loop()
        STATION.on_button = lambda code: loop.call_soon_threadsafe(
            lambda: loop.create_task(station_button(brain.gate, transport, code))
        )

    limit = float(os.environ.get("RUN_SECONDS", "0"))
    if limit:
        async def stopper():
            await asyncio.sleep(limit)
            await task.queue_frame(EndFrame())

        asyncio.get_running_loop().create_task(stopper())

    await PipelineRunner(handle_sigint=True).run(task)
    if brain.brain is not None:
        brain.brain.reset()
    if TIMINGS:
        log("timings:", json.dumps({k: round(v, 3) for k, v in TIMINGS.items()}))


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level=os.environ.get("PIPECAT_LOG_LEVEL", "INFO"))
    # Watchdog: exit cleanly for systemd restart if Pipecat marks audio transport fatal.
    logger.add(
        lambda m: (print("fatal pipeline error, exiting for restart", flush=True), os._exit(4))
        if "can no longer do its job" in str(m)
        else None,
        level="ERROR",
    )
    asyncio.run(main())
