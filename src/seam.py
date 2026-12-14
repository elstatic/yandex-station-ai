"""Fish Audio seam click smoother.

With `latency="balanced"`, Fish Audio stitches phrase chunks at sample index 131072
(and multiples) from the start of a phrase, occasionally producing a sharp waveform
discontinuity (audible click). `SeamFixer` replaces ±32 samples around each seam with
a smooth cubic Hermite interpolation curve while adding only ~1.5 ms of buffering latency.
"""

import numpy as np

PERIOD = 131072
HALF = 32


class SeamFixer:
    """Streaming cubic-Hermite click remover for 16-bit mono PCM streams."""

    def __init__(self, sr: int = 44100):
        self.sr = sr
        self.reset()

    def reset(self):
        self.hold = np.zeros(0, np.float32)  # buffered tail samples
        self.pos = 0                          # stream index of hold[0]
        self.phrase = None                    # stream index where current phrase started
        self.prev_silent = True
        self.fixed = 0

    def process(self, pcm: bytes) -> bytes:
        x = np.frombuffer(pcm, "<i2").astype(np.float32)
        if not len(x):
            return b""
        start = self.pos + len(self.hold)
        if self.prev_silent or self.phrase is None:
            self.phrase = start
        tail = x[-max(1, int(self.sr * 0.01)) :]
        self.prev_silent = bool(np.sqrt(np.mean(tail * tail)) < 5.0)
        buf = np.concatenate([self.hold, x])
        b0 = self.pos
        k = max(1, (b0 - self.phrase + HALF) // PERIOD)
        while True:
            p = self.phrase + k * PERIOD
            if p - HALF - 1 < b0:
                k += 1
                continue
            if p + HALF >= b0 + len(buf):
                break
            i = p - b0
            a, b = i - HALF - 1, i + HALF
            n = b - a
            t = np.arange(1, n, dtype=np.float32) / n
            m0 = (buf[a] - buf[a - 1]) * n if a > 0 else 0.0
            m1 = (buf[b + 1] - buf[b]) * n if b + 1 < len(buf) else 0.0
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            buf[a + 1 : b] = h00 * buf[a] + h10 * m0 + h01 * buf[b] + h11 * m1
            self.fixed += 1
            k += 1
        keep = 2 * HALF + 2
        if len(buf) > keep:
            out, self.hold = buf[:-keep], buf[-keep:]
        else:
            out, self.hold = np.zeros(0, np.float32), buf
        self.pos = b0 + len(out)
        return np.clip(out, -32768, 32767).astype("<i2").tobytes()

    def flush(self) -> bytes:
        out = self.hold
        self.pos += len(out)
        self.hold = np.zeros(0, np.float32)
        return np.clip(out, -32768, 32767).astype("<i2").tobytes()
