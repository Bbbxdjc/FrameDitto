from dataclasses import dataclass
import math

import numpy as np


FPS = 25
SAMPLE_RATE = 16000
BLOCK_SAMPLES = SAMPLE_RATE // FPS


@dataclass(frozen=True)
class EnergyConfig:
    gate_dbfs: float = -45.0
    full_dbfs: float = -20.0
    attack_ms: float = 25.0
    release_ms: float = 100.0

    def __post_init__(self):
        values = (self.gate_dbfs, self.full_dbfs, self.attack_ms, self.release_ms)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Audio configuration must contain finite numbers.")
        if not self.gate_dbfs < self.full_dbfs <= 0:
            raise ValueError("Require gate_dbfs < full_dbfs <= 0.")
        if min(self.attack_ms, self.release_ms) <= 0:
            raise ValueError("Attack and release times must be positive.")


class MouthEnvelope:
    def __init__(self, config):
        self.config = config
        self.opening = 0.0

    def update(self, samples, sample_rate=SAMPLE_RATE):
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        dbfs = 20.0 * math.log10(max(rms, 1e-6))
        span = self.config.full_dbfs - self.config.gate_dbfs
        target = min(1.0, max(0.0, (dbfs - self.config.gate_dbfs) / span))
        tau = self.config.attack_ms if target > self.opening else self.config.release_ms
        alpha = -math.expm1(-1000 * len(samples) / (sample_rate * tau))
        self.opening += alpha * (target - self.opening)
        if target == 0 and self.opening < 0.01:
            self.opening = 0.0
        return dbfs, target, self.opening


def audio_blocks(samples):
    for start in range(0, len(samples), BLOCK_SAMPLES):
        yield start, samples[start:start + BLOCK_SAMPLES]
