"""Explicit Stage 1 contract and simulation-only scope definitions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WipingContract:
    table_size: tuple[float, float] = (0.70, 0.70)
    pad_size: tuple[float, float] = (0.10, 0.10)
    roi_size: tuple[float, float] = (0.20, 0.15)
    force_ceiling: float = 1.0
    sweeps: int = 3
    time_limit: float = 120.0

    @property
    def stage1_target_area(self):
        return 0.70 * self.table_size[0] * self.table_size[1]

    @property
    def roi_area(self):
        return self.roi_size[0] * self.roi_size[1]


class CoverageGrid:
    """Swept contact footprint, never a claim about physical dirt removal."""

    def __init__(self, center=(0.31, -0.20), size=(0.20, 0.15), resolution=0.005):
        nx, ny = [int(np.ceil(s / resolution)) for s in size]
        self.x = np.linspace(center[0] - size[0] / 2, center[0] + size[0] / 2, nx)
        self.y = np.linspace(center[1] - size[1] / 2, center[1] + size[1] / 2, ny)
        self.xx, self.yy = np.meshgrid(self.x, self.y)
        self.covered = np.zeros_like(self.xx, dtype=bool)

    def update(
        self,
        position,
        contact_force,
        normal,
        pad_size=(0.10, 0.10),
        force_ceiling=1.0,
        rotation=None,
    ):
        if not (0.05 <= contact_force <= force_ceiling and normal[2] > 0.94):
            return
        delta = np.stack([self.xx - position[0], self.yy - position[1]])
        if rotation is not None:
            delta = (np.linalg.inv(rotation[:2, :2]) @ delta.reshape(2, -1)).reshape(
                delta.shape
            )
        self.covered |= (np.abs(delta[0]) <= pad_size[0] / 2) & (
            np.abs(delta[1]) <= pad_size[1] / 2
        )

    @property
    def fraction(self):
        return float(self.covered.mean())


def smoothstep(value):
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def reference_xy(t, duration=15.0):
    """Three continuous strokes, with smooth reversals and lateral transitions."""
    stroke = min(int(t / (duration / 3)), 2)
    phase = min((t - stroke * duration / 3) / (duration / 3), 1.0)
    u = smoothstep(phase)
    x = 0.25 + 0.12 * (u if stroke % 2 == 0 else 1.0 - u)
    y = -0.235 + 0.035 * (stroke + u)
    return np.array([x, y])
