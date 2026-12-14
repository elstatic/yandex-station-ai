"""Yandex Station Lite hardware I/O: acoustic echo cancellation, LED ring, buttons, whisper detection.

Audio from a rooted Yandex Station Lite is streamed over SSH via ALSA `plug:multi_capture`
(6 channels at 16 kHz: channels 0..3 are the PDM microphones, channels 4..5 are the
hardware-synchronized speaker loopback reference).

Station Lite Linux input keycodes (`/dev/input/event0`, `/dev/input/event1`):
  - 113 (KEY_MUTE): physical microphone mute button
  - 114 (KEY_VOLDOWN): capacitive volume down
  - 115 (KEY_VOLUP): capacitive volume up
  - 582 (KEY_VOICECOMMAND): capacitive top assistant touch button
"""

import os
import shlex
import struct
import subprocess
import threading
import time

from .fdaf import FDAF

KEY_MUTE = 113
KEY_VOLDOWN = 114
KEY_VOLUP = 115
KEY_VOICE = 582


class Aec:
    """10-ms mono 16 kHz acoustic echo canceller: `process(mic, ref) -> clean_mic` (bytes int16).

    Engines (via `AEC_ENGINE` env var):
      - `fdaf` (default): PBFDAF + STFT residual suppressor (`src/fdaf.py`).
        Measured on Station Lite: ~21 dB echo suppression with ~1-2 dB near-end attenuation.
      - `webrtc`: optional `livekit.rtc.AudioProcessingModule` (~8 dB echo suppression).
    """

    def __init__(self, sr: int = 16000, ns: bool = True, engine: str | None = None):
        import numpy as np

        self.np = np
        self.sr = sr
        self.n = sr // 100
        self.engine = (engine or os.environ.get("AEC_ENGINE", "fdaf")).strip().lower()

        if self.engine == "webrtc":
            from livekit import rtc

            self.rtc = rtc
            self.apm = rtc.AudioProcessingModule(
                echo_cancellation=True,
                noise_suppression=ns,
                high_pass_filter=True,
                auto_gain_control=False,
            )
            try:
                self.apm.set_stream_delay_ms(int(os.environ.get("AEC_DELAY_MS", "5")))
            except Exception:
                pass
        else:
            from scipy.signal import butter, sosfilt_zi

            self.f = FDAF(
                B=self.n,
                P=int(os.environ.get("AEC_P", "16")),
                mu=float(os.environ.get("AEC_MU", "0.3")),
                res=float(os.environ.get("AEC_RES", "3.0")),
                floor=float(os.environ.get("AEC_FLOOR", "0.03")),
            )
            self.sos = butter(4, 100, "highpass", fs=sr, output="sos")
            self.zm = sosfilt_zi(self.sos) * 0
            self.zr = sosfilt_zi(self.sos) * 0

    def process(self, mic: bytes, ref: bytes) -> bytes:
        if self.engine == "webrtc":
            rtc, n = self.rtc, self.n
            r = rtc.AudioFrame(ref, self.sr, 1, n)
            self.apm.process_reverse_stream(r)
            m = rtc.AudioFrame(mic, self.sr, 1, n)
            self.apm.process_stream(m)
            return bytes(m.data)

        from scipy.signal import sosfilt

        np = self.np
        m, self.zm = sosfilt(self.sos, np.frombuffer(mic, "<i2").astype(np.float64), zi=self.zm)
        r, self.zr = sosfilt(self.sos, np.frombuffer(ref, "<i2").astype(np.float64), zi=self.zr)
        o = self.f.block(m, r)
        return np.clip(o, -32768, 32767).astype("<i2").tobytes()


class Station:
    """Controls the station LED ring and listens for physical/touch button events over SSH."""

    def __init__(
        self,
        remote_cmd,
        log=print,
        led_bin: str | None = None,
        input_devices: tuple[str, ...] = ("/dev/input/event0", "/dev/input/event1"),
        start_buttons: bool = True,
    ):
        self.remote_cmd = remote_cmd
        self.log = log
        self.led_bin = led_bin or os.environ.get("STATION_LED_BIN", "/data/opt/bin/station-led")
        self.input_devices = input_devices
        self.sh = None
        self.led_state = None
        self.lock = threading.Lock()
        self.on_button = None  # callback(keycode: int) invoked from reader thread
        if start_buttons:
            threading.Thread(target=self._buttons, daemon=True).start()

    def _shell(self):
        if self.sh is None or self.sh.poll() is not None:
            self.sh = subprocess.Popen(
                self.remote_cmd(["sh"]),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        return self.sh

    def run(self, line: str):
        """Send a shell command to the persistent remote shell on the station."""
        with self.lock:
            for _ in range(2):
                try:
                    self._shell().stdin.write((line + "\n").encode())
                    return
                except (BrokenPipeError, OSError):
                    self.sh = None

    def led(self, state: str, force: bool = False):
        """Set LED ring animation/state (`listening`, `thinking`, `speaking`, `error`, `off`, `mute`)."""
        if state == self.led_state and not force:
            return
        self.led_state = state
        self.run(f"{shlex.quote(self.led_bin)} {shlex.quote(state)}")

    def led_level(self, percent: int):
        """Show volume bar (0..100) on the LED ring."""
        self.led_state = None
        self.run(f"{shlex.quote(self.led_bin)} level {int(percent)}")

    def _buttons(self):
        # Linux 32-bit input_event struct: timeval (II) + type (H) + code (H) + value (i) = 16 bytes
        reader_cmd = " & ".join(f"cat {shlex.quote(d)}" for d in self.input_devices) + "; wait"
        while True:
            try:
                p = subprocess.Popen(
                    self.remote_cmd(["sh", "-c", reader_cmd]),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                buf = b""
                while True:
                    ch = p.stdout.read(16)
                    if not ch:
                        break
                    buf += ch
                    while len(buf) >= 16:
                        _sec, _usec, typ, code, val = struct.unpack("IIHHi", buf[:16])
                        buf = buf[16:]
                        if typ == 1 and val == 1 and self.on_button:
                            try:
                                self.on_button(code)
                            except Exception as e:
                                self.log("button handler error:", repr(e))
            except Exception as e:
                self.log("buttons reader error:", repr(e))
            time.sleep(3)


def tonal_fraction(pcm: bytes, sr: int = 16000) -> float | None:
    """Estimate fraction of voiced/tonal frames among loud frames for whisper detection.

    Normal speech produces strong autocorrelation peaks at pitch lags (70..300 Hz),
    typically giving 0.25..0.75 (0.16..0.61 after AEC). Whispered speech is unvoiced
    noise and typically gives 0.00..0.12. Returns `None` if audio is too short.
    """
    import numpy as np

    x = np.frombuffer(pcm, "<i2").astype(np.float64)
    if len(x) < sr // 2:
        return None
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    X[freqs < 100] = 0
    x = np.fft.irfft(X, len(x))

    fr, hop = 512, 160
    frames = [x[i : i + fr] for i in range(0, len(x) - fr, hop)]
    if not frames:
        return None
    en = np.array([np.sqrt(np.mean(q * q)) for q in frames])
    loud = en > max(float(np.percentile(en, 60)), 1e-6)
    voiced = []
    lo, hi = sr // 300, sr // 70
    for q, is_loud in zip(frames, loud):
        if not is_loud:
            continue
        q = q - q.mean()
        c = np.correlate(q, q, "full")[len(q) - 1 :]
        if c[0] <= 0:
            continue
        voiced.append(float((c / c[0])[lo:hi].max()) > 0.55)
    return float(np.mean(voiced)) if len(voiced) >= 10 else None
