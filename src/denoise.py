"""Optional RNNoise denoiser + adaptive gain control (AGC) for 16 kHz mono PCM16.

`Clean().process(pcm_bytes) -> pcm_bytes` preserves chunk length.
When `denoise=True`, audio is resampled to 48 kHz (soxr) for 480-sample RNNoise frames
and resampled back to 16 kHz. When `denoise=False`, AGC runs directly at 16 kHz with
minimal CPU usage and no native RNNoise dependency.
"""

import ctypes
import numpy as np


class Clean:
    """Streaming noise suppression and automatic gain normalizer for wake-word detection."""

    def __init__(
        self,
        agc: bool = True,
        target_rms: float = 3000.0,
        max_gain: float = 8.0,
        quiet: int = 150,
        denoise: bool = True,
    ):
        self.agc = agc
        self.target = target_rms
        self.max_gain = max_gain
        self.gain = 1.0
        self.speech_prob = 0.0
        self.quiet = quiet
        self.denoise = denoise
        self.st = None
        self._destroy = None
        self._lib = None

        if self.denoise:
            import soxr
            from pyrnnoise.rnnoise import FRAME_SIZE, create, destroy, lib

            self.frame_size = FRAME_SIZE
            self.st = create()
            self._destroy = destroy
            self._lib = lib
            self.up = soxr.ResampleStream(16000, 48000, 1, dtype="int16", quality="HQ")
            self.down = soxr.ResampleStream(48000, 16000, 1, dtype="int16", quality="HQ")
            self.buf48 = np.zeros(0, np.int16)
            self.out16 = np.zeros(0, np.int16)
            self.f = np.zeros(FRAME_SIZE, np.float32)
            self.ptr = self.f.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            self.frame_size = 160  # 10 ms at 16 kHz
            self.buf16 = np.zeros(0, np.int16)

    def __del__(self):
        if self.st is not None and self._destroy is not None:
            try:
                self._destroy(self.st)
            except Exception:
                pass

    def _apply_agc(self, y: np.ndarray, prob: float) -> np.ndarray:
        if not self.agc:
            return y
        rms = float(np.sqrt(np.mean(y * y)) + 1e-3)
        if prob > 0.6 and rms > 50.0:
            want = min(self.max_gain, max(0.5, self.target / rms))
            self.gain += (want - self.gain) * 0.1
        return y * self.gain

    def process(self, pcm: bytes) -> bytes:
        x = np.frombuffer(pcm, "<i2")
        if not len(x):
            return b""

        if not self.denoise:
            # Fast 16 kHz path (AGC + quiet gate only).
            self.buf16 = np.concatenate([self.buf16, x])
            outs = []
            probs = []
            while len(self.buf16) >= self.frame_size:
                fr = self.buf16[: self.frame_size]
                self.buf16 = self.buf16[self.frame_size :]
                if int(np.abs(fr).max()) < self.quiet:
                    outs.append(np.zeros(self.frame_size, np.float32))
                    probs.append(0.0)
                else:
                    outs.append(fr.astype(np.float32))
                    probs.append(1.0)
            if not outs:
                return b"\x00" * len(pcm)
            y = np.concatenate(outs)
            self.speech_prob = max(probs)
            y = self._apply_agc(y, self.speech_prob)
            out = np.clip(y, -32000, 32000).astype(np.int16)
            if len(out) < len(x):
                out = np.concatenate([np.zeros(len(x) - len(out), np.int16), out])
            return out[: len(x)].astype("<i2").tobytes()

        # Full 48 kHz RNNoise path.
        self.buf48 = np.concatenate([self.buf48, self.up.resample_chunk(x)])
        outs = []
        probs = []
        while len(self.buf48) >= self.frame_size:
            fr = self.buf48[: self.frame_size]
            self.buf48 = self.buf48[self.frame_size :]
            if int(np.abs(fr).max()) < self.quiet:
                outs.append(np.zeros(self.frame_size, np.float32))
                probs.append(0.0)
                continue
            self.f[:] = fr
            probs.append(self._lib.rnnoise_process_frame(self.st, self.ptr, self.ptr))
            outs.append(self.f.copy())
        if outs:
            y = np.concatenate(outs)
            self.speech_prob = max(probs)
            y = self._apply_agc(y, self.speech_prob)
            y16 = self.down.resample_chunk(np.clip(y, -32000, 32000).astype(np.int16))
            self.out16 = np.concatenate([self.out16, y16])

        n = len(x)
        if len(self.out16) >= n:
            r, self.out16 = self.out16[:n], self.out16[n:]
        else:
            r = np.concatenate([np.zeros(n - len(self.out16), np.int16), self.out16])
            self.out16 = np.zeros(0, np.int16)
        return r.astype("<i2").tobytes()
