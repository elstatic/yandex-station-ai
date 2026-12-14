"""Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF) with residual echo suppressor.

Designed for synchronous multi-channel capture (e.g. Yandex Station Lite `plug:multi_capture`:
channels 0..3 microphones, channel 4 speaker playback reference).
"""

import numpy as np


class FDAF:
    """Overlap-save PBFDAF adaptive echo canceller with optional STFT residual echo suppression.

    Args:
        B: Block size in samples (default 160 = 10 ms at 16 kHz).
        P: Number of filter partitions (echo tail length = B * P samples).
        mu: Adaptation step size (0 < mu <= 1).
        res: Residual echo suppression strength (0 disables post-filter).
        floor: Minimum gain floor for the residual suppressor (prevents musical noise / cutouts).
        smooth: Power spectrum exponential smoothing factor (0..1).
    """

    def __init__(self, B=160, P=12, mu=0.4, res=1.0, floor=0.08, smooth=0.6):
        self.B = B
        self.P = P
        self.mu = mu
        self.F = 2 * B
        self.K = B + 1
        self.W = np.zeros((P, self.K), dtype=complex)
        self.X = np.zeros((P, self.K), dtype=complex)
        self.xbuf = np.zeros(2 * B, dtype=np.float64)
        self.pow = np.full(self.K, 1e3, dtype=np.float64)
        self.res = res
        self.floor = floor
        self.smooth = smooth
        self.Se = np.full(self.K, 1e3, dtype=np.float64)
        self.Sy = np.zeros(self.K, dtype=np.float64)
        self.win = np.hanning(2 * B + 1)[:-1] ** 0.5
        self.prev_e = np.zeros(B, dtype=np.float64)
        self.ola = np.zeros(B, dtype=np.float64)
        self.ebuf = np.zeros(2 * B, dtype=np.float64)
        self.ybuf = np.zeros(2 * B, dtype=np.float64)

    def block(self, mic, ref):
        """Process one block of length `B` of microphone and speaker reference samples."""
        B = self.B
        self.xbuf = np.concatenate([self.xbuf[B:], ref])
        Xn = np.fft.rfft(self.xbuf)
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = Xn

        Y = (self.W * self.X).sum(0)
        y = np.fft.irfft(Y)[B:]
        e = mic - y

        E = np.fft.rfft(np.concatenate([np.zeros(B), e]))
        px = np.abs(Xn) ** 2
        self.pow = 0.9 * self.pow + 0.1 * px
        self.lt = 0.995 * getattr(self, "lt", float(px.mean())) + 0.005 * float(px.mean())

        # Freeze filter adaptation when speaker is silent so room noise does not corrupt weights.
        if px.mean() > 0.05 * self.lt:
            G = self.mu * np.conj(self.X) * E / (self.P * (self.pow + 0.5 * self.lt) + 1e-3)
            g = np.fft.irfft(G, axis=1)
            g[:, B:] = 0
            self.W += np.fft.rfft(g, axis=1)

        if not self.res:
            return e

        # Half-overlap STFT residual echo suppressor based on error e and estimated echo y.
        self.ebuf = np.concatenate([self.ebuf[B:], e])
        self.ybuf = np.concatenate([self.ybuf[B:], y])
        Ef = np.fft.rfft(self.ebuf * self.win)
        Yf = np.fft.rfft(self.ybuf * self.win)
        self.Se = self.smooth * self.Se + (1.0 - self.smooth) * np.abs(Ef) ** 2
        self.Sy = self.smooth * self.Sy + (1.0 - self.smooth) * np.abs(Yf) ** 2
        Gm = np.clip(1.0 - self.res * self.Sy / (self.Se + 1e-6), self.floor, 1.0)
        o = np.fft.irfft(Ef * Gm) * self.win
        out = self.ola + o[:B]
        self.ola = o[B:]
        return out

    def run(self, mic, ref):
        """Process full 1-D arrays of microphone and reference signals."""
        B = self.B
        n = len(mic) // B * B
        out = np.zeros(len(mic), dtype=np.float64)
        for i in range(0, n, B):
            out[i : i + B] = self.block(mic[i : i + B], ref[i : i + B])
        return out.astype(np.float32)
