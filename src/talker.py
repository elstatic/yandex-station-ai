"""Two-tier voice assistant brain: fast conversational LLM + optional background worker.

The fast LLM answers immediately and can emit inline action tags (never spoken aloud):
  - `[[MUSIC: <query>]]` / `[[МУЗЫКА: <query>]]` — play a song/artist/album/playlist
  - `[[STOP]]` / `[[СТОП]]`, `[[PAUSE]]` / `[[ПАУЗА]]`, `[[NEXT]]` / `[[ДАЛЬШЕ]]`,
    `[[RESUME]]` / `[[ПРОДОЛЖИ]]`, `[[WAVE]]` / `[[ВОЛНА]]`, `[[LIKE]]` / `[[ЛАЙК]]`
  - `[[VOLUME: 6]]` / `[[ГРОМКОСТЬ: 6]]` — speaker volume (0..10, %, or +/-N)
  - `[[HOME: <device>; <action>]]` / `[[ДОМ: <device>; <action>]]` — smart home control
  - `[[TASK: <instruction>]]` / `[[ДЕЛО: <instruction>]]` — delegate a slow background task

When a background task finishes, its spoken summary is queued in `self.reports` and
surfaced via `spontaneous_turn(timeout)`.
"""

import os
import queue
import re
import subprocess
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_VOLUME_BIN = os.path.join(REPO_ROOT, "bin", "station-volume")

TASK_RE = re.compile(r"\[\[\s*(?:TASK|ДЕЛО)\s*:\s*(.*?)\]\]", re.S | re.I)
MUSIC_RE = re.compile(r"\[\[\s*(?:MUSIC|МУЗЫКА)\s*:\s*(.*?)\]\]", re.S | re.I)
PLAYER_RE = re.compile(
    r"\[\[\s*(STOP|PAUSE|NEXT|RESUME|WAVE|LIKE|СТОП|ПАУЗА|ДАЛЬШЕ|ПРОДОЛЖИ|ВОЛНА|ЛАЙК)\s*\]\]",
    re.I,
)
VOLUME_RE = re.compile(r"\[\[\s*(?:VOLUME|ГРОМКОСТЬ)\s*:\s*(.*?)\]\]", re.S | re.I)
HOME_RE = re.compile(r"\[\[\s*(?:HOME|ДОМ)\s*:\s*(.*?)\]\]", re.S | re.I)
ANY_MARK_RE = re.compile(r"\[\[.*?\]\]", re.S)

PLAYER_CMD_MAP = {
    "stop": "stop",
    "стоп": "stop",
    "pause": "pause",
    "пауза": "pause",
    "next": "next",
    "дальше": "next",
    "resume": "resume",
    "продолжи": "resume",
    "wave": "wave",
    "волна": "wave",
    "like": "like",
    "лайк": "like",
}


class TalkerBrain:
    """Fast conversational brain with inline device/music/home tags and async background worker."""

    spontaneous = True

    def __init__(
        self,
        log=print,
        *,
        fast=None,
        make_doer=None,
        make_fallback=None,
        music=None,
        home=None,
        volume_handler=None,
        prompt_path: str | None = None,
        warm: bool = True,
        start_worker: bool = True,
    ):
        self.log = log
        self.fast = fast or self._make_fast(prompt_path)
        self.make_doer = make_doer
        self.make_fallback = make_fallback
        self._music_obj = music
        self._home_obj_cached = home
        self._volume_handler = volume_handler

        self.doer = None
        self.fallback_doer = None
        self.deeds: queue.Queue = queue.Queue()
        self.reports: queue.Queue = queue.Queue()
        self.running: list[str] = []
        self.lock = threading.Lock()

        if start_worker:
            threading.Thread(target=self._doer_loop, daemon=True).start()
        if warm:
            try:
                self.fast.warm()
            except Exception as e:
                self.log("talker warm failed:", repr(e))

    def _make_fast(self, prompt_path: str | None = None):
        from .fastbrain import FastBrain

        path = prompt_path or os.environ.get("ASSISTANT_PROMPT", "").strip()
        if not path:
            candidate = os.path.join(REPO_ROOT, "prompts", "assistant-fast.md.example")
            path = candidate if os.path.isfile(candidate) else None
        return FastBrain(persona=path)

    def _get_home(self):
        if self._home_obj_cached is None:
            from .smart_home import SmartHome

            self._home_obj_cached = SmartHome(log=self.log)
        return self._home_obj_cached if self._home_obj_cached.enabled() else None

    def _get_music(self):
        if self._music_obj is None:
            from .music import MusicController

            self._music_obj = MusicController(log=self.log)
        return self._music_obj

    def _reminder(self) -> str:
        with self.lock:
            busy = "; ".join(self.running[-3:])
        parts = [f"Сейчас фоновый помощник работает над: {busy}." if busy else ""]
        h = self._get_home()
        if h is not None:
            if not hasattr(self, "_home_sum") or time.time() - self._home_sum[0] > 600:
                self._home_sum = (time.time(), h.summary())
            parts.append(self._home_sum[1])
        return "\n".join(p for p in parts if p)

    def ask(self, text: str, first_timeout: float = 8, total_timeout: float = 60):
        """Stream spoken sentences while intercepting and executing inline `[[...]]` tags."""
        t0 = time.time()
        logged = False
        self.fast.reminder = self._reminder()
        held = ""
        for chunk in self.fast.ask(text, first_timeout=first_timeout, total_timeout=total_timeout):
            if not logged:
                model_name = getattr(self.fast, "model", "unknown")
                self.log(f"talker first chunk {time.time() - t0:.2f}s ({model_name})")
                logged = True
            s = held + (" " if held else "") + chunk
            held = ""
            if "[[" in s and "]]" not in s[s.index("[[") :]:
                held = s
                continue  # wait for the closing `]]` before voicing
            self._dispatch_marks(s)
            s = ANY_MARK_RE.sub("", s).strip()
            if "[[" in s:
                s = s[: s.index("[[")].strip()
            if s:
                yield s

        if held:
            raw = held + "]]" if "[[" in held and not ANY_MARK_RE.search(held) else held
            self._dispatch_marks(raw)
            rest = ANY_MARK_RE.sub("", held)
            rest = rest[: rest.index("[[")] if "[[" in rest else rest
            if rest.strip():
                yield rest.strip()

    def cancel(self):
        self.fast.cancel()

    def reset(self):
        self.fast.reset()

    def alive(self) -> bool:
        return True

    def _dispatch_marks(self, s: str):
        for m in TASK_RE.finditer(s):
            self._give_task(m.group(1).strip())
        for m in MUSIC_RE.finditer(s):
            self._handle_music(m.group(1).strip())
        for m in PLAYER_RE.finditer(s):
            cmd = PLAYER_CMD_MAP.get(m.group(1).lower())
            if cmd:
                self._handle_player(cmd)
        for m in HOME_RE.finditer(s):
            self._handle_home(m.group(1).strip())
        for m in VOLUME_RE.finditer(s):
            self._handle_volume(m.group(1).strip())

    def _handle_volume(self, v: str):
        """Parse volume spec: `6` (0..10 scale -> 60%), `40%`, `+1` (+10%), `-20%`."""
        v_clean = v.replace(" ", "")
        m = re.fullmatch(r"([+-]?)(\d{1,3})(%?)", v_clean)
        if not m:
            self.log("volume: unrecognized value:", v)
            return
        sign, n, pct = m.group(1), int(m.group(2)), m.group(3)
        val = n if pct or n > 10 else n * 10
        arg = f"{val}%{sign}" if sign else f"{val}%"
        if self._volume_handler is not None:
            self._volume_handler(arg)
            return
        vol_bin = os.environ.get("STATION_VOLUME_BIN", DEFAULT_VOLUME_BIN)
        try:
            r = subprocess.run([vol_bin, arg], capture_output=True, text=True, timeout=10)
            self.log("volume by talker:", v, "->", r.stdout.strip())
        except Exception as e:
            self.log("volume error:", repr(e))

    def _handle_home(self, spec: str):
        h = self._get_home()
        if h is None:
            return
        name, _, action = spec.partition(";")

        def run():
            try:
                res = h.act(name.strip(), action.strip())
            except Exception as e:
                self.log("smart_home error:", repr(e))
                res = "Умный дом не ответил."
            if res:
                self.reports.put(res)
            self.fast.remember(f"[умный дом: {spec}]", res or "сделано")

        threading.Thread(target=run, daemon=True).start()

    def _handle_player(self, cmd: str):
        music = self._get_music()
        self.log("music control:", cmd)

        def run():
            try:
                res = music.control(cmd)
                if cmd == "wave" and res:
                    self.fast.remember("[включена «Моя волна»]", res)
                elif cmd == "like":
                    self.fast.remember("[лайк треку]", res or "нечего лайкать")
            except Exception as e:
                self.log("music control error:", repr(e))

        threading.Thread(target=run, daemon=True).start()

    def _handle_music(self, query: str):
        if not query:
            return
        music = self._get_music()

        def run():
            try:
                title = music.play(query)
            except Exception as e:
                self.log("music play error:", repr(e))
                title = None
            if title is None:
                self.reports.put(f"Не нашёл «{query}». Попробуй сказать иначе.")
            self.fast.remember(f"[включена музыка по запросу «{query}»]", title or "не нашлось")

        threading.Thread(target=run, daemon=True).start()

    def _give_task(self, task: str):
        if not task:
            return
        if self.make_doer is None:
            self.log("task ignored (no background worker configured):", task[:150])
            self.reports.put("Фоновый агент не настроен. Укажите DOER_MODE в .env.")
            return
        self.log("task queued for doer:", task[:150])
        with self.lock:
            self.running.append(task)
        self.deeds.put(task)

    def _doer_answer(self, task: str, fallback: bool = False) -> str:
        attr = "fallback_doer" if fallback else "doer"
        factory = self.make_fallback if fallback else self.make_doer
        brain = getattr(self, attr)
        if brain is None:
            brain = factory()
            setattr(self, attr, brain)
        said = list(brain.ask(task, first_timeout=900, total_timeout=1200))
        return " ".join(said).strip() or "Помощник закончил, но ничего не сказал."

    def _doer_loop(self):
        while True:
            task = self.deeds.get()
            t0 = time.time()
            try:
                text = self._doer_answer(task)
            except Exception as e:
                self.log("doer error:", repr(e))
                if self.doer is not None:
                    try:
                        self.doer.reset()
                    except Exception:
                        pass
                if self.make_fallback is None:
                    text = "Не получилось выполнить поручение, помощник сломался. Попробуй ещё раз."
                else:
                    try:
                        self.log("doer switching to fallback")
                        text = self._doer_answer(task, fallback=True)
                    except Exception as e2:
                        self.log("fallback doer error:", repr(e2))
                        text = "Не получилось выполнить поручение, оба помощника сломались. Попробуй ещё раз."
                        if self.fallback_doer is not None:
                            try:
                                self.fallback_doer.reset()
                            except Exception:
                                pass
            self.log(f"doer done {time.time() - t0:.0f}s:", text[:200])
            with self.lock:
                if task in self.running:
                    self.running.remove(task)
            self.fast.remember(f"[итог помощника по задаче «{task[:200]}»]", text)
            self.reports.put(text)

    def spontaneous_turn(self, timeout: float = 1.0):
        try:
            text = self.reports.get(timeout=timeout)
        except queue.Empty:
            return None
        sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
        return iter(sents)
