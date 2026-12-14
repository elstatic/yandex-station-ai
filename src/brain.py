"""Pluggable LLM brain factory supporting API LLMs and optional CLI coding agents.

Modes (via `BRAIN_MODE` env var):
  - `talker` (default): two-tier `TalkerBrain` (fast streaming API LLM + inline music/home/volume
    tags + optional background agent controlled by `DOER_MODE`)
  - `api`: direct `FastBrain` streaming API client (Anthropic / Groq / OpenAI-compatible)
  - `claude`: persistent `claude -p` CLI session (Claude Code)
  - `codex`: persistent `codex app-server` JSON-RPC session (Codex CLI)
  - `cmd`: custom command runner via `CUSTOM_BRAIN_CMD`
"""

import datetime
import json
import os
import queue
import re
import shlex
import signal
import shutil
import subprocess
import threading
import time
import zoneinfo

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENT_END = re.compile(r"(.+?[.!?…]+)(\s+|$)", re.S)
DAYS_RU = [
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
]


def _now_label() -> str:
    tz_name = os.environ.get("ASSISTANT_TIMEZONE", "Europe/Moscow")
    try:
        d = datetime.datetime.now(zoneinfo.ZoneInfo(tz_name))
    except Exception:
        d = datetime.datetime.now()
    return f"{DAYS_RU[d.weekday()]}, {d:%d.%m.%Y, %H:%M} ({tz_name})"


def _proxy_env(base_env: dict | None = None) -> dict:
    env = dict(base_env or os.environ)
    px = os.environ.get("LLM_PROXY", "").strip()
    if px:
        env.update(HTTPS_PROXY=px, HTTP_PROXY=px, https_proxy=px, http_proxy=px)
    return env


def _read_prompt(path: str | None, fallback: str) -> str:
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return fallback


class ClaudeBrain:
    """Persistent `claude -p` CLI streaming brain."""

    def __init__(
        self,
        log=print,
        *,
        cwd: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        persona: str | None = None,
        full: bool = False,
        reminder: str = "Отвечай голосом: коротко, естественно и по делу.",
        tools: str = "Bash",
    ):
        self.log = log
        self.cwd = cwd or os.environ.get("AGENT_WORKDIR", os.getcwd())
        self.claude_bin = os.environ.get("CLAUDE_BIN", "").strip() or shutil.which("claude") or "claude"
        self.model = model or os.environ.get("CLAUDE_MODEL", "haiku")
        self.effort = effort or os.environ.get("CLAUDE_EFFORT", "").strip() or None
        self.persona = persona or os.environ.get(
            "ASSISTANT_PROMPT", os.path.join(REPO_ROOT, "prompts", "assistant-chat.md.example")
        )
        self.full = full
        self.reminder = reminder
        self.tools = tools
        self.p = None
        self.lock = threading.Lock()
        self.lines: queue.Queue = queue.Queue()

    def _start(self):
        args = [
            self.claude_bin,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--model",
            self.model,
            "--permission-mode",
            "bypassPermissions",
            "--no-session-persistence",
        ]
        if self.effort:
            args += ["--effort", self.effort]
        if self.persona and os.path.isfile(self.persona):
            if self.full:
                args += ["--append-system-prompt-file", self.persona]
            else:
                args += [
                    "--system-prompt-file",
                    self.persona,
                    "--setting-sources",
                    "",
                    "--strict-mcp-config",
                    "--tools",
                    self.tools,
                ]
        env = _proxy_env()
        for k in [k for k in env if k.startswith("CLAUDE_CODE_") or k in ("CLAUDECODE", "CLAUDE_PID")]:
            env.pop(k, None)
        self.p = subprocess.Popen(
            args,
            cwd=self.cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.lines = queue.Queue()

        def pump(p=self.p, q=self.lines):
            for line in p.stdout:
                q.put(line)
            q.put(None)

        threading.Thread(target=pump, daemon=True).start()
        self.log("claude brain started, pid", self.p.pid)

    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def reset(self):
        if self.alive():
            try:
                self.p.kill()
            except Exception:
                pass
        self.p = None

    def cancel(self):
        if not self.alive():
            return
        try:
            self.p.stdin.write(
                json.dumps(
                    {
                        "type": "control_request",
                        "request_id": f"int-{time.time():.0f}",
                        "request": {"subtype": "interrupt"},
                    }
                )
                + "\n"
            )
            self.p.stdin.flush()
        except Exception:
            self.reset()

    def ask(self, text: str, first_timeout: float = 25, total_timeout: float = 240):
        with self.lock:
            if not self.alive():
                self._start()
            content = f"[сейчас {_now_label()}." + (f" {self.reminder}" if self.reminder else "") + f"]\n{text}"
            self.p.stdin.write(
                json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
            )
            self.p.stdin.flush()

            buf = ""
            got = False
            t0 = time.time()
            while True:
                limit = (first_timeout if not got else total_timeout) - (time.time() - t0)
                try:
                    line = self.lines.get(timeout=max(limit, 0.1))
                except queue.Empty:
                    self.reset()
                    raise TimeoutError("claude brain timeout")
                if line is None:
                    self.p = None
                    if not got:
                        raise RuntimeError("claude brain exited unexpectedly")
                    break
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                t = m.get("type")
                if t == "stream_event":
                    ev = m["event"]
                    d = ev.get("delta", {})
                    if m.get("parent_tool_use_id"):
                        continue
                    if d.get("type") == "text_delta":
                        buf += d["text"]
                        while mm := SENT_END.match(buf):
                            s = mm.group(1).strip()
                            buf = buf[mm.end() :]
                            if s:
                                got = True
                                yield s
                    elif ev.get("type") == "content_block_stop" and buf.strip():
                        got = True
                        yield buf.strip()
                        buf = ""
                elif t == "result":
                    if buf.strip():
                        got = True
                        yield buf.strip()
                    if m.get("is_error") and not got:
                        raise RuntimeError("claude error: " + str(m.get("result"))[:150])
                    break


class CodexBrain:
    """Persistent `codex app-server` JSON-RPC streaming brain."""

    def __init__(
        self,
        log=print,
        *,
        cwd: str | None = None,
        persona: str | None = None,
        reminder: str = "Отвечай голосом: коротко, естественно и по делу.",
        readonly: bool = False,
        model: str | None = None,
        effort: str | None = None,
    ):
        self.log = log
        self.cwd = cwd or os.environ.get("AGENT_WORKDIR", os.getcwd())
        self.codex_bin = os.environ.get("CODEX_BIN", "").strip() or shutil.which("codex") or "codex"
        self.persona = persona or os.environ.get(
            "ASSISTANT_PROMPT", os.path.join(REPO_ROOT, "prompts", "assistant-chat.md.example")
        )
        self.reminder = reminder
        self.readonly = readonly
        self.model = model or os.environ.get("CODEX_MODEL", "gpt-4.1-mini")
        self.effort = effort if effort is not None else os.environ.get("CODEX_EFFORT", "low")
        self.tier = os.environ.get("CODEX_TIER", "").strip()

        self.notes: list[str] = []
        self.p = None
        self.lock = threading.Lock()
        self.wlock = threading.Lock()
        self.msgs: queue.Queue = queue.Queue()
        self.thread_id = None
        self.turn_id = None
        self.nid = 0

    def _send(self, obj: dict):
        with self.wlock:
            self.p.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self.p.stdin.flush()

    def _req(self, method: str, params: dict) -> int:
        self.nid += 1
        rid = self.nid
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return rid

    def _wait(self, rid: int, timeout: float = 30) -> dict:
        t0 = time.time()
        while True:
            try:
                m = self.msgs.get(timeout=max(timeout - (time.time() - t0), 0.1))
            except queue.Empty:
                raise TimeoutError("codex brain: no reply to request")
            if m is None:
                raise RuntimeError("codex brain died")
            if m.get("id") == rid and "method" not in m:
                if "error" in m:
                    raise RuntimeError("codex error: " + str(m["error"])[:200])
                return m.get("result") or {}
            self._auto(m)

    def _auto(self, m: dict):
        if "method" in m and "id" in m:
            meth = m["method"]
            res = (
                {"decision": "approved"}
                if meth in ("applyPatchApproval", "execCommandApproval")
                else {"decision": "accept"}
                if "requestApproval" in meth
                else None
            )
            if res is None:
                self._send({"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32601, "message": "unsupported"}})
            else:
                self._send({"jsonrpc": "2.0", "id": m["id"], "result": res})

    def _start(self):
        args = [
            self.codex_bin,
            "app-server",
            "-c",
            f'model="{self.model}"',
            "-c",
            f'model_reasoning_effort="{self.effort}"',
            "-c",
            "features.memories=false",
            "-c",
            "plugins={}",
            "-c",
            "mcp_servers={}",
            "-c",
            "project_doc_max_bytes=0",
        ]
        if self.tier:
            args += ["-c", f'service_tier="{self.tier}"']
        env = _proxy_env()
        for k in [k for k in env if k.startswith("CODEX_") and k != "CODEX_HOME"]:
            env.pop(k, None)
        self.p = subprocess.Popen(
            args,
            cwd=self.cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.msgs = queue.Queue()
        self.thread_id = None
        self.turn_id = None

        def pump(p=self.p, q=self.msgs):
            for line in p.stdout:
                try:
                    q.put(json.loads(line))
                except ValueError:
                    pass
            q.put(None)

        threading.Thread(target=pump, daemon=True).start()
        self._wait(
            self._req(
                "initialize",
                {
                    "clientInfo": {"name": "yandex-station-ai", "title": "Yandex Station AI", "version": "1"},
                    "capabilities": None,
                },
            )
        )
        self._send({"jsonrpc": "2.0", "method": "initialized"})
        self.log("codex brain started, pid", self.p.pid)

    def _new_thread(self):
        dev_prompt = _read_prompt(self.persona, "Ты — голосовой ассистент. Отвечай коротко и понятно.")
        if self.readonly:
            dev_prompt += "\nНе используй инструменты и команды; только отвечай текстом."
        r = self._wait(
            self._req(
                "thread/start",
                {
                    "model": self.model,
                    "cwd": self.cwd,
                    "approvalPolicy": "never",
                    "sandbox": "read-only" if self.readonly else "danger-full-access",
                    "baseInstructions": None,
                    "developerInstructions": dev_prompt,
                    "ephemeral": True,
                },
            )
        )
        self.thread_id = r["thread"]["id"]

    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def reset(self):
        self.thread_id = None
        self.notes = []

    def _kill(self):
        if self.alive():
            try:
                self.p.kill()
            except Exception:
                pass
        self.p = None
        self.thread_id = None

    def cancel(self):
        if not self.alive() or not self.thread_id or not self.turn_id:
            return
        try:
            self._req("turn/interrupt", {"threadId": self.thread_id, "turnId": self.turn_id})
        except Exception:
            self._kill()

    def ask(self, text: str, first_timeout: float = 25, total_timeout: float = 240):
        with self.lock:
            if not self.alive():
                self._start()
            if not self.thread_id:
                self._new_thread()
            context = "\n".join(self.notes)
            self.notes.clear()
            prefix = f"[сейчас {_now_label()}. {self.reminder}]\n"
            rid = self._req(
                "turn/start",
                {
                    "threadId": self.thread_id,
                    "effort": self.effort,
                    "input": [
                        {"type": "text", "text": prefix + (context + "\n" if context else "") + text, "text_elements": []}
                    ],
                },
            )
            buf = ""
            got = False
            t0 = time.time()
            self.turn_id = None

            def flush():
                nonlocal buf, got
                s = buf.strip()
                buf = ""
                if s:
                    got = True
                    return s
                return None

            while True:
                limit = (first_timeout if not got else total_timeout) - (time.time() - t0)
                try:
                    m = self.msgs.get(timeout=max(limit, 0.1))
                except queue.Empty:
                    self._kill()
                    raise TimeoutError("codex brain timeout")
                if m is None:
                    self.p = None
                    self.thread_id = None
                    if not got:
                        raise RuntimeError("codex brain died")
                    break
                meth = m.get("method")
                if meth is None:
                    if m.get("id") == rid:
                        if "error" in m:
                            raise RuntimeError("codex error: " + str(m["error"])[:200])
                        self.turn_id = (m.get("result") or {}).get("turn", {}).get("id") or self.turn_id
                    continue
                if "id" in m:
                    self._auto(m)
                    continue
                prm = m.get("params") or {}
                if meth == "turn/started":
                    self.turn_id = prm.get("turn", {}).get("id") or self.turn_id
                elif meth == "item/agentMessage/delta":
                    buf += prm.get("delta", "")
                    while mm := SENT_END.match(buf):
                        s = mm.group(1).strip()
                        buf = buf[mm.end() :]
                        if s:
                            got = True
                            yield s
                elif meth in ("item/started", "item/completed"):
                    if s := flush():
                        yield s
                elif meth == "turn/completed":
                    if s := flush():
                        yield s
                    turn = prm.get("turn") or {}
                    self.turn_id = None
                    if turn.get("status") == "failed" and not got:
                        raise RuntimeError("codex error: " + str(turn.get("error"))[:150])
                    break


class CommandBrain:
    """Generic one-shot CLI agent runner configured via `CUSTOM_BRAIN_CMD`.

    Reads prompt text on stdin (or substitutes `{prompt}` in the command template)
    and yields stdout sentences.
    """

    def __init__(self, cmd: str, log=print, cwd: str | None = None, persona: str | None = None):
        self.cmd = cmd
        self.log = log
        self.cwd = cwd or os.environ.get("AGENT_WORKDIR", os.getcwd())
        self.persona = persona
        self.p = None
        self.lock = threading.Lock()

    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def cancel(self):
        p = self.p
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def reset(self):
        self.cancel()
        self.p = None

    def ask(self, text: str, first_timeout: float = 120, total_timeout: float = 600):
        with self.lock:
            sys_txt = _read_prompt(self.persona, "")
            full_prompt = f"{sys_txt}\n\n{text}".strip() if sys_txt else text
            if "{prompt}" in self.cmd:
                argv = [a.replace("{prompt}", full_prompt) for a in shlex.split(self.cmd)]
                stdin_data = None
            else:
                argv = shlex.split(self.cmd)
                stdin_data = full_prompt
            self.p = subprocess.Popen(
                argv,
                cwd=self.cwd,
                env=_proxy_env(),
                stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out, err = self.p.communicate(input=stdin_data, timeout=total_timeout)
            except subprocess.TimeoutExpired:
                self.cancel()
                raise TimeoutError("custom command brain timeout")
            if self.p.returncode:
                raise RuntimeError(f"command exited {self.p.returncode}: {(err or out).strip()[-250:]}")
            ans = out.strip()
            if not ans:
                raise RuntimeError("command brain returned empty output")
            for s in re.split(r"(?<=[.!?…])\s+", ans):
                if s.strip():
                    yield s.strip()


def _make_doer_factory(mode: str, log, cwd: str, doer_prompt: str):
    mode = (mode or "none").strip().lower()
    if mode in ("", "none", "off", "0"):
        return None
    if mode == "claude":
        return lambda: ClaudeBrain(
            log=log,
            cwd=cwd,
            persona=doer_prompt,
            full=True,
            model=os.environ.get("DOER_CLAUDE_MODEL", os.environ.get("CLAUDE_MODEL", "sonnet")),
            effort=os.environ.get("DOER_CLAUDE_EFFORT", "medium"),
            reminder="Выполни задачу и в конце коротко отчитайся голосом.",
        )
    if mode == "codex":
        return lambda: CodexBrain(
            log=log,
            cwd=cwd,
            persona=doer_prompt,
            model=os.environ.get("DOER_CODEX_MODEL", os.environ.get("CODEX_MODEL", "o4-mini")),
            effort=os.environ.get("DOER_CODEX_EFFORT", "medium"),
            reminder="Выполни задачу и в конце коротко отчитайся голосом.",
        )
    if mode == "cmd":
        cmd = os.environ.get("DOER_CMD", os.environ.get("CUSTOM_BRAIN_CMD", "")).strip()
        if not cmd:
            raise RuntimeError("DOER_MODE=cmd requires DOER_CMD or CUSTOM_BRAIN_CMD")
        return lambda: CommandBrain(cmd, log=log, cwd=cwd, persona=doer_prompt)
    raise ValueError(f"Unknown DOER_MODE: {mode!r}")


def make_brain(log=print, cwd: str | None = None, kind: str | None = None):
    """Instantiate the configured voice brain."""
    mode = (kind or os.environ.get("BRAIN_MODE", "talker")).strip().lower()
    workdir = cwd or os.environ.get("AGENT_WORKDIR", os.getcwd())
    chat_prompt = os.environ.get(
        "ASSISTANT_PROMPT", os.path.join(REPO_ROOT, "prompts", "assistant-chat.md.example")
    )
    fast_prompt = os.environ.get(
        "ASSISTANT_PROMPT", os.path.join(REPO_ROOT, "prompts", "assistant-fast.md.example")
    )
    doer_prompt = os.environ.get(
        "DOER_PROMPT", os.path.join(REPO_ROOT, "prompts", "assistant-doer.md.example")
    )

    if mode in ("api", "fast"):
        from .fastbrain import FastBrain

        brain = FastBrain(persona=chat_prompt)
        try:
            brain.warm()
        except Exception as e:
            log("fastbrain warm failed:", repr(e))
        return brain

    if mode == "talker":
        from .talker import TalkerBrain

        doer = _make_doer_factory(os.environ.get("DOER_MODE", "none"), log, workdir, doer_prompt)
        fallback = _make_doer_factory(os.environ.get("DOER_FALLBACK_MODE", "none"), log, workdir, doer_prompt)
        return TalkerBrain(log=log, make_doer=doer, make_fallback=fallback, prompt_path=fast_prompt)

    if mode == "claude":
        return ClaudeBrain(log=log, cwd=workdir, persona=chat_prompt)

    if mode == "codex":
        return CodexBrain(log=log, cwd=workdir, persona=chat_prompt)

    if mode == "cmd":
        cmd = os.environ.get("CUSTOM_BRAIN_CMD", "").strip()
        if not cmd:
            raise RuntimeError("BRAIN_MODE=cmd requires CUSTOM_BRAIN_CMD")
        return CommandBrain(cmd, log=log, cwd=workdir, persona=chat_prompt)

    raise ValueError(f"Unsupported BRAIN_MODE: {mode!r} (expected: talker, api, claude, codex, cmd)")
