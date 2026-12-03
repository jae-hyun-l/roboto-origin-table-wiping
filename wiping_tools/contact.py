"""Baseline-relative effort contact detector. Threshold requires robot calibration."""

from dataclasses import dataclass

import numpy as np


@dataclass
class EffortContactDetector:
    threshold_nm: float
    release_nm: float
    consecutive: int = 3
    active: bool = False
    _hits: int = 0

    def update(self, measured_effort, free_space_prediction, *, fresh=True):
        """Absolute residual detects increased or reduced load in selected arm joints.

        Inputs must use matching joint order, signs and units. This detects contact
        evidence, not a calibrated normal force. Stale/invalid input requests a stop.
        """
        residual = np.asarray(measured_effort) - np.asarray(free_space_prediction)
        if not fresh or not np.isfinite(residual).all():
            self.active, self._hits = False, 0
            raise ValueError("Fresh finite effort feedback is required")
        score = float(np.linalg.norm(residual))
        if self.active:
            self.active = score >= self.release_nm
        else:
            self._hits = self._hits + 1 if score >= self.threshold_nm else 0
            self.active = self._hits >= self.consecutive
        if not self.active and score < self.threshold_nm:
            self._hits = 0
        return self.active
