"""Streaming multi-provider LLM client for low-latency voice assistants.

Supports:
  - Anthropic Messages API (`anthropic:<model>`) with prompt caching
  - Groq OpenAI-compatible API (`groq:<model>`)
  - Generic OpenAI-compatible endpoints (`openai:<model>`, configurable via `OPENAI_BASE_URL`,
    works with OpenAI, OpenRouter, vLLM, Ollama, LiteLLM, etc.)

Yields sentences (and optionally an early first clause at a comma/dash) as tokens arrive,
minimizing time-to-first-audio. Supports barge-in cancellation and speculative decoding.
"""

import datetime
import json
import os
import re
import threading
import time
import zoneinfo

import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODELS = ["groq:llama-3.3-70b-versatile"]

CHECK = re.compile(r"\[?\s*\(\(.*?\)\)\s*\]?", re.S)
SENT_END = re.compile(r"(.+?[.!?…]+)(\s+|$)", re.S)
FIRST_BREAK = re.compile(r"[,;:—–]|\s-(?=\s)")
FIRST_WORDS = 4
WORD = re.compile(r"[^\W_]+")
TAGS = re.compile(r"\[[^\]]*\]")

DAYS_RU = [
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
]


def first_chunk(buf: str):
    """Return `(chunk, rest)` if the first clause can already be synthesized at a comma/dash."""
    for m in FIRST_BREAK.finditer(buf):
        head, rest = buf[: m.end()], buf[m.end() :]
        if not rest[:1].isspace():
            continue  # decimal number or unfinished word
        if head.count("[") != head.count("]"):
            continue  # inside an intonation or action tag
        if len(WORD.findall(TAGS.sub(" ", head))) >= FIRST_WORDS:
            return head.strip(), rest
    return None


def norm(text: str) -> str:
    """Normalize phrase text for speculation matching."""
    return " ".join(WORD.findall((text or "").lower().replace("ё", "е")))


class Handle:
    """Tracks one in-flight HTTP streaming request for clean barge-in cancellation."""

    def __init__(self):
        self.cancelled = False
        self.response = None

    def cancel(self):
        self.cancelled = True
        r = self.response
        if r is not None:
            try:
                r.close()
            except Exception:
                pass


class Speculation:
    """Speculative reply started before end-of-turn fires; committed only if dialogue is unchanged."""

    def __init__(self, brain, text: str):
        self.text = text
        self.key = norm(text)
        self.base = brain.history_key()
        self.handle = Handle()
        self.sentences = []
        self.said = ""
        self.error = None
        self.done = False
        self.started = time.monotonic()
        self.first_at = None
        self.cond = threading.Condition()
        messages = brain.messages(text)
        threading.Thread(target=self._run, args=(brain, messages), daemon=True).start()

    def _run(self, brain, messages):
        out = {}
        try:
            for sentence in brain._generate(messages, self.handle, 8, 60, out):
                with self.cond:
                    if self.first_at is None:
                        self.first_at = time.monotonic()
                    self.sentences.append(sentence)
                    self.cond.notify_all()
        except Exception as e:
            self.error = e
        finally:
            with self.cond:
                self.said = out.get("said", "")
                self.done = True
                self.cond.notify_all()

    @property
    def ready(self) -> bool:
        return bool(self.sentences)

    def usable(self, history_key) -> bool:
        return (
            not self.handle.cancelled
            and history_key == self.base
            and not (self.done and self.error and not self.sentences)
        )

    def cancel(self):
        self.handle.cancel()

    def follow(self, timeout: float = 65):
        i = 0
        while True:
            with self.cond:
                while i >= len(self.sentences) and not self.done:
                    if not self.cond.wait(timeout):
                        self.handle.cancel()
                        raise RuntimeError("speculation stalled")
                if i < len(self.sentences):
                    sentence = self.sentences[i]
                    i += 1
                else:
                    if self.error and not self.said:
                        raise self.error
                    return self.said
            yield sentence


def _groq_options(model: str) -> dict:
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low"}
    if model.startswith("qwen/"):
        return {"reasoning_effort": "none"}
    return {}


def _anthropic_system(parts: list[str]) -> list[dict]:
    persona, tail = parts
    return [
        {"type": "text", "text": persona, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": tail},
    ]


def _anthropic_turns(turns: list[dict]) -> list[dict]:
    if not turns:
        return turns
    last = dict(turns[-1])
    last["content"] = [{"type": "text", "text": last["content"], "cache_control": {"type": "ephemeral"}}]
    return [*turns[:-1], last]


class FastBrain:
    """Streaming API brain with model fallback chain, prompt caching, and barge-in support."""

    def __init__(
        self,
        persona: str | None = None,
        *,
        system_prompt: str | None = None,
        reminder: str = "",
        keys: dict[str, str] | None = None,
        max_tokens: int = 350,
        models: list[str] | None = None,
        proxy: str | None = None,
        timezone: str | None = None,
        openai_base_url: str | None = None,
        web_search: bool = False,
    ):
        if system_prompt is not None:
            self.system = system_prompt
        elif persona and os.path.isfile(persona):
            with open(persona, encoding="utf-8") as f:
                self.system = f.read()
        else:
            self.system = (
                "Ты — полезный голосовой ассистент. Отвечай по-русски, кратко и естественно, "
                "как в живом разговоре, без списков и markdown-разметки."
            )

        self.reminder = reminder
        self.timezone = timezone or os.environ.get("ASSISTANT_TIMEZONE", "Europe/Moscow")
        self.openai_url = (
            openai_base_url
            or os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_URL).strip()
            or DEFAULT_OPENAI_URL
        )
        if not self.openai_url.endswith("/chat/completions"):
            self.openai_url = self.openai_url.rstrip("/") + "/chat/completions"

        env_keys = {
            "anthropic": os.environ.get("ANTHROPIC_API_KEY", "").strip(),
            "groq": os.environ.get("GROQ_API_KEY", "").strip(),
            "openai": os.environ.get("OPENAI_API_KEY", "").strip(),
        }
        if keys:
            env_keys.update({k: v for k, v in keys.items() if v})
        self.keys = {k: v for k, v in env_keys.items() if v}

        env_models = [m.strip() for m in os.environ.get("LLM_MODELS", "").split(",") if m.strip()]
        chain = models or env_models or self._auto_models()
        self.models = [m for m in chain if self._provider_ready(m.split(":", 1)[0])]
        if not self.models:
            raise RuntimeError(
                "No LLM API key configured for models "
                f"{chain!r}. Set GROQ_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY."
            )

        self.max_tokens = max_tokens
        self.web = web_search
        self.history: list[dict] = []
        self.session = requests.Session()
        px = proxy if proxy is not None else os.environ.get("LLM_PROXY", "").strip()
        if px:
            self.session.proxies = {"http": px, "https": px}

        self.current = Handle()
        self.epoch = 0
        self.clock = None
        self.lock = threading.Lock()
        self.model = self.models[0]
        self.usage: list[dict] = []

    def _auto_models(self) -> list[str]:
        out = []
        if "groq" in self.keys:
            out.append("groq:llama-3.3-70b-versatile")
        if "anthropic" in self.keys:
            out.append("anthropic:claude-haiku-4-5")
        if "openai" in self.keys:
            out.append("openai:gpt-4.1-mini")
        return out or list(DEFAULT_MODELS)

    def _provider_ready(self, provider: str) -> bool:
        if provider == "openai" and self.openai_url != DEFAULT_OPENAI_URL:
            # Local OpenAI-compatible servers (Ollama, vLLM) may not require a key.
            return True
        return provider in self.keys

    def alive(self) -> bool:
        return True

    def warm(self):
        """Warm TLS connections before the first user turn."""
        if "anthropic" in self.keys:
            self.session.get(
                "https://api.anthropic.com/v1/models",
                timeout=10,
                headers=self.anthropic_headers(),
            )
        if "groq" in self.keys:
            self.session.get(
                "https://api.groq.com/openai/v1/models",
                timeout=10,
                headers={"Authorization": "Bearer " + self.keys["groq"]},
            )

    def anthropic_headers(self) -> dict:
        return {
            "x-api-key": self.keys["anthropic"],
            "anthropic-version": "2023-06-01",
        }

    def messages(self, text: str):
        if self.clock is None:
            try:
                tz = zoneinfo.ZoneInfo(self.timezone)
                d = datetime.datetime.now(tz)
            except Exception:
                d = datetime.datetime.now()
            self.clock = f"Сейчас {DAYS_RU[d.weekday()]}, {d:%d.%m.%Y, %H:%M} ({self.timezone})."
        tail = self.clock + ("\n" + self.reminder if self.reminder else "")
        turns = [{"role": m["role"], "content": m["content"]} for m in self.history]
        return [self.system, tail], [*turns, {"role": "user", "content": text}]

    def history_key(self):
        return tuple((m["role"], m["content"]) for m in self.history)

    def _stream(self, spec: str, messages, first_timeout: float, handle=None):
        provider, model = spec.split(":", 1)
        system, turns = messages

        if provider == "anthropic":
            payload = {
                "model": model,
                "stream": True,
                "system": _anthropic_system(system),
                "messages": _anthropic_turns(turns),
                "max_tokens": self.max_tokens,
            }
            if self.web:
                payload["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}]
            r = self.session.post(
                ANTHROPIC_URL,
                headers=self.anthropic_headers(),
                stream=True,
                timeout=(4, first_timeout),
                json=payload,
            )
        elif provider == "groq":
            r = self.session.post(
                GROQ_URL,
                headers={"Authorization": "Bearer " + self.keys["groq"]},
                stream=True,
                timeout=(4, first_timeout),
                json={
                    "model": model,
                    "stream": True,
                    "temperature": 0.6,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "system", "content": "\n\n".join(system)}, *turns],
                    **_groq_options(model),
                },
            )
        elif provider == "openai":
            headers = {"Content-Type": "application/json"}
            if self.keys.get("openai"):
                headers["Authorization"] = "Bearer " + self.keys["openai"]
            r = self.session.post(
                self.openai_url,
                headers=headers,
                stream=True,
                timeout=(4, first_timeout),
                json={
                    "model": model,
                    "stream": True,
                    "temperature": 0.6,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "system", "content": "\n\n".join(system)}, *turns],
                },
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {provider!r}")

        if r.status_code != 200:
            body = r.text[:300]
            r.close()
            self.usage.append({"provider": provider, "model": model, "error": f"http {r.status_code}"})
            raise RuntimeError(f"{spec} http {r.status_code}: {body}")

        if handle is not None:
            handle.response = r
            if handle.cancelled:
                r.close()
                raise RuntimeError(f"{spec} cancelled")

        meter = {"provider": provider, "model": model}
        self.usage.append(meter)

        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if provider == "anthropic":
                u = (d.get("message") or {}).get("usage") if d.get("type") == "message_start" else d.get("usage")
                if u:
                    meter.update({k: v for k, v in u.items() if isinstance(v, int)})
                if d.get("type") == "content_block_delta" and d["delta"].get("text"):
                    yield d["delta"]["text"]
                elif d.get("type") == "error":
                    raise RuntimeError(f"{spec} stream error")
            else:
                u = d.get("usage") or (d.get("x_groq") or {}).get("usage")
                if u:
                    meter.update(
                        input_tokens=u.get("prompt_tokens", 0),
                        output_tokens=u.get("completion_tokens", 0),
                    )
                delta = (d.get("choices") or [{}])[0].get("delta", {})
                if delta.get("content"):
                    yield delta["content"]

    def _generate(self, messages, handle, first_timeout, total_timeout, out):
        said = ""
        first = True
        try:
            for i, model in enumerate(self.models):
                buf = ""
                t0 = time.monotonic()
                try:
                    for piece in self._stream(model, messages, first_timeout, handle):
                        if handle.cancelled:
                            break
                        self.model = model
                        buf += piece
                        said += piece
                        out["said"] = said
                        if "((" in buf:
                            if "))" not in buf[buf.index("((") :]:
                                continue
                            buf = CHECK.sub("", buf).lstrip()
                        while m := SENT_END.match(buf):
                            buf = buf[m.end() :]
                            if m.group(1).strip():
                                first = False
                                yield m.group(1).strip()
                        if first and (c := first_chunk(buf)):
                            first = False
                            chunk, buf = c
                            yield chunk
                        if time.monotonic() - t0 > total_timeout:
                            break
                    break
                except (requests.RequestException, RuntimeError, ValueError, AttributeError):
                    if handle.cancelled:
                        buf = ""
                        break
                    if said or i == len(self.models) - 1:
                        raise
                finally:
                    handle.response = None
            if buf.strip() and not handle.cancelled:
                yield buf.strip()
        finally:
            out["said"] = said

    def speculate(self, text: str) -> Speculation:
        return Speculation(self, text)

    def ask(self, text: str, first_timeout: float = 8, total_timeout: float = 60, turn=None, already: str = "", spec=None):
        return self._ask(text, first_timeout, total_timeout, turn, already, spec, self.epoch)

    def _ask(self, text, first_timeout, total_timeout, turn, already, spec, epoch):
        with self.lock:
            if self.epoch != epoch:
                if spec is not None:
                    spec.cancel()
                return
            if spec is not None:
                if not already and spec.usable(self.history_key()):
                    self.current = spec.handle
                    said = yield from spec.follow()
                    if said.strip() and not (turn and turn.get("drop")):
                        self.remember(spec.text, said.strip(), turn)
                    return
                spec.cancel()
            note = (
                f"\n[Пока ты думал, ты уже сказал вслух: «{already}». Продолжай сразу с сути.]"
                if already
                else ""
            )
            messages = self.messages(text + note)
            handle = self.current = Handle()
            out = {}
            yield from self._generate(messages, handle, first_timeout, total_timeout, out)
            said = out.get("said", "")
            if said.strip() and not (turn and turn.get("drop")):
                self.remember(text, (already + " " + said).strip(), turn)

    def remember(self, user: str, assistant: str, turn=None):
        self.history += [
            {"role": "user", "content": user, "turn": turn},
            {"role": "assistant", "content": assistant},
        ]

    def drop(self, turn):
        turn["drop"] = True
        if len(self.history) >= 2 and self.history[-2].get("turn") is turn:
            del self.history[-2:]

    def cancel(self):
        self.epoch += 1
        self.current.cancel()

    def reset(self):
        self.cancel()
        self.history = []
        self.clock = None
