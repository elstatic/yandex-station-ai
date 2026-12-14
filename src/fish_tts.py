"""Parallel HTTP streaming TTS client for Fish Audio with seam-click smoothing.

Compared to Fish Audio's WebSocket endpoint, parallel HTTP requests (one per sentence,
ordered via a feeder queue) avoid inter-sentence synthesis stalls and eliminate the
~0.85 s reconnect penalty after barge-in interruptions.
"""

import asyncio
import collections
import time

import aiohttp
from pipecat.frames.frames import InterruptionFrame, TTSAudioRawFrame
from pipecat.services.tts_service import TTSService

from .seam import SeamFixer

URL = "https://api.fish.audio/v1/tts"
PAUSE = "⏸"
PAUSE_SECONDS = 0.9


class FishHttpTTS(TTSService):
    """Pipecat TTSService backed by Fish Audio HTTP streaming API."""

    def __init__(
        self,
        *,
        api_key: str,
        voice: str = "",
        model: str = "s1",
        latency: str = "balanced",
        sample_rate: int = 44100,
        parallel: int = 2,
        proxy: str | None = None,
        log=print,
        label: str = "assistant",
        temperature: float | None = None,
        seam_fix: bool = True,
        **kw,
    ):
        super().__init__(
            push_stop_frames=True,
            push_start_frame=True,
            pause_frame_processing=True,
            sample_rate=sample_rate,
            **kw,
        )
        self.api_key = api_key
        self.voice = voice
        self.model = model
        self.latency = latency
        self.parallel = max(1, int(parallel))
        self.proxy = proxy or None
        self.log = log
        self.label = label
        self.temperature = temperature
        self.seam_fix = seam_fix

        self._session = None
        self._sem = None
        self._seq = 0
        self._pending = collections.deque()
        self._tasks = {}
        self._feeder = None
        self._pauses = {}
        self._turn_first = True
        self._st = None

    def can_generate_metrics(self):
        return True

    async def start(self, frame):
        await super().start(frame)
        if self._session is None:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=4, sock_read=30),
                connector=aiohttp.TCPConnector(limit=8, keepalive_timeout=60),
            )
            self._sem = asyncio.Semaphore(self.parallel)

    async def _close(self):
        await self._abort()
        if self._session is not None:
            try:
                await self._session.close()
            except Exception:
                pass
            self._session = None

    async def stop(self, frame):
        await super().stop(frame)
        await self._close()

    async def cancel(self, frame):
        await super().cancel(frame)
        await self._close()

    async def cleanup(self):
        await super().cleanup()
        await self._close()

    async def _abort(self):
        """Drop all pending and in-flight synthesis tasks on barge-in."""
        self._pending.clear()
        tasks = list(self._tasks.values())
        self._tasks.clear()
        if self._feeder is not None:
            f, self._feeder = self._feeder, None
            await self.cancel_task(f)
        for t in tasks:
            await self.cancel_task(t)
        self._turn_first = True

    async def _handle_interruption(self, frame: InterruptionFrame, direction):
        await self._abort()
        await super()._handle_interruption(frame, direction)

    async def run_tts(self, text: str, context_id: str):
        if self._session is None:
            await self.start(None)
        seq = self._seq
        self._seq += 1
        if PAUSE in text:
            self._pauses[seq] = PAUSE_SECONDS * text.count(PAUSE)
            text = text.replace(PAUSE, "")
        q = asyncio.Queue()
        self._pending.append((seq, context_id, q))
        self._tasks[seq] = self.create_task(self._fetch(seq, text, q))
        if self._feeder is None or self._feeder.done():
            self._feeder = self.create_task(self._feed())
        yield None

    async def _fetch(self, seq: int, text: str, q: asyncio.Queue):
        async with self._sem:
            t0 = time.time()
            first = True
            payload = {
                "text": text,
                "format": "pcm",
                "sample_rate": self.sample_rate,
                "latency": self.latency,
            }
            if self.voice:
                payload["reference_id"] = self.voice
            if self.temperature:
                payload["temperature"] = self.temperature
            try:
                async with self._session.post(
                    URL,
                    proxy=self.proxy,
                    headers={"Authorization": f"Bearer {self.api_key}", "model": self.model},
                    json=payload,
                ) as r:
                    if r.status != 200:
                        self.log(f"fish http {r.status}: {(await r.text())[:120]}")
                        return
                    odd = b""
                    async for ch in r.content.iter_chunked(8192):
                        ch = odd + ch
                        cut = len(ch) - len(ch) % 2
                        odd = ch[cut:]
                        if cut:
                            if first:
                                first = False
                                if self._turn_first:
                                    self._turn_first = False
                                    self._st = [t0, 0.0, time.time(), 0]
                                    self.log(f"fish first byte {time.time() - t0:.2f}s ({self.label})")
                            if self._st:
                                self._st[1] += cut / 2 / self.sample_rate
                                self._st[2] = time.time()
                                self._st[3] += 1
                            q.put_nowait(ch[:cut])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.log(f"fish http error: {type(e).__name__} {str(e)[:100]}")
            finally:
                q.put_nowait(None)

    async def _feed(self):
        """Emit synthesized audio strictly in sentence order while fetching in parallel."""
        while self._pending:
            seq, ctx, q = self._pending.popleft()
            seam = SeamFixer(self.sample_rate) if self.seam_fix else None
            while True:
                b = await q.get()
                if b is None:
                    break
                if seam is not None:
                    n0 = seam.fixed
                    out = seam.process(b)
                    if seam.fixed > n0:
                        self.log(
                            "fish seam smoothed (phrase sample %d)"
                            % (((seam.pos - seam.phrase) // 131072) * 131072)
                        )
                else:
                    out = b
                if out:
                    await self.append_to_audio_context(
                        ctx, TTSAudioRawFrame(out, self.sample_rate, 1, context_id=ctx)
                    )
            if seam is not None:
                tail = seam.flush()
                if tail:
                    await self.append_to_audio_context(
                        ctx, TTSAudioRawFrame(tail, self.sample_rate, 1, context_id=ctx)
                    )
            pause = self._pauses.pop(seq, 0)
            if pause:
                silence = b"\x00\x00" * int(self.sample_rate * pause)
                await self.append_to_audio_context(
                    ctx, TTSAudioRawFrame(silence, self.sample_rate, 1, context_id=ctx)
                )
            self._tasks.pop(seq, None)

        if not self._tasks:
            self._turn_first = True
            if self._st and self._st[1]:
                wall = self._st[2] - self._st[0]
                self.log(
                    f"fish synth ({self.label}, {self.parallel} parallel): "
                    f"{self._st[1]:.1f}s audio in {wall:.1f}s = {self._st[1] / max(wall, 0.01):.1f}x realtime"
                )
            self._st = None
