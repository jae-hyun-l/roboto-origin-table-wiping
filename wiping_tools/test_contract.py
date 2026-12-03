"""Check physical acceptance logic and contact semantics without a GPU."""

import numpy as np
import pytest

from .contact import EffortContactDetector
from .contract import CoverageGrid, WipingContract, reference_xy


def test_roi_is_explicitly_smaller_than_stage1_goal():
    c = WipingContract()
    assert c.roi_area == pytest.approx(0.03)
    assert c.stage1_target_area == pytest.approx(0.343)


def test_strokes_are_continuous_at_reversal():
    for t in (5, 10):
        assert np.linalg.norm(reference_xy(t - 1e-6) - reference_xy(t + 1e-6)) < 1e-6


def test_coverage_requires_contact_force_limit_and_pad_orientation():
    grid = CoverageGrid()
    for force, normal in [(0, [0, 0, 1]), (2, [0, 0, 1]), (0.6, [1, 0, 0])]:
        grid.update([0.31, -0.2, 0.74], force, normal)
    assert grid.fraction == 0
    grid.update([0.31, -0.2, 0.74], 0.6, [0, 0, 1])
    assert grid.fraction > 0


def test_contact_can_reduce_measured_torque_and_needs_persistence():
    detector = EffortContactDetector(0.5, 0.2)
    assert not detector.update([1], [2])
    assert not detector.update([1], [2])
    assert detector.update([1], [2])
    assert detector.update([1.7], [2])
    assert not detector.update([1.9], [2])
    with pytest.raises(ValueError):
        detector.update([1], [2], fresh=False)
