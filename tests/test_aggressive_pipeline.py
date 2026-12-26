"""Regression tests for aggressive_pipeline exploit solvers and scoring guards."""

from __future__ import annotations

import numpy as np
import onnx
import pytest

from neurogolf import constants, dsl, validator
from neurogolf.aggressive_pipeline import (
    ExploitAntiTransposeSolver,
    ExploitColorToConstantSolver,
    ExploitCropAnyCornerSolver,
    ExploitFlipBothSolver,
    ExploitRepeatTileSolver,
    ExploitRot90Solver,
    ExploitRot270Solver,
    ExploitScaleDownSolver,
    ExploitScaleUpSolver,
    ExploitTransposeSolver,
)

_FULL = np.array([[(r * 3 + c) % 10 for c in range(30)] for r in range(30)], dtype=int)


def _task(inp: np.ndarray, out: np.ndarray) -> dict:
    return {
        "train": [{"input": inp.tolist(), "output": out.tolist()}],
        "test": [{"input": inp.tolist(), "output": out.tolist()}],
    }


def _assert_valid_and_exact(solver, task: dict) -> None:
    model = solver.attempt(task)
    assert model is not None, f"{solver.name} returned None"
    onnx.checker.check_model(model)
    ok, msg = dsl.validate_model_structure(model)
    assert ok, msg
    ev = validator.evaluate_model(model, task)
    assert ev["structural_ok"], ev["structural_msg"]
    assert ev["functional_ok"], ev["functional_failures"]
    assert ev["eligible_for_points"]


@pytest.mark.parametrize(
    ("solver", "inp", "out"),
    [
        (ExploitTransposeSolver(), _FULL, _FULL.T),
        (ExploitRot90Solver(), _FULL, np.rot90(_FULL, 1)),
        (ExploitRot270Solver(), _FULL, np.rot90(_FULL, 3)),
        (ExploitFlipBothSolver(), _FULL, np.flip(_FULL, axis=(0, 1))),
        (ExploitAntiTransposeSolver(), _FULL, np.flip(_FULL.T, axis=(0, 1))),
    ],
)
def test_dihedral_exploit_solvers_pass_ssa_and_ort(solver, inp: np.ndarray, out: np.ndarray) -> None:
    _assert_valid_and_exact(solver, _task(inp, out))


def test_exploit_crop_any_corner_bottom_right() -> None:
    inp = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 0, 1, 2], [3, 4, 5, 6]])
    out = inp[2:, 2:]
    _assert_valid_and_exact(ExploitCropAnyCornerSolver(), _task(inp, out))


def test_exploit_color_to_constant() -> None:
    inp = np.array([[1, 2, 3], [4, 5, 6]])
    out = np.full((2, 3), 7, dtype=int)
    _assert_valid_and_exact(ExploitColorToConstantSolver(), _task(inp, out))


def test_exploit_repeat_tile_passes_scalar_pad() -> None:
    inp = np.array([[1, 2], [3, 4]])
    out = np.tile(inp, (2, 3))
    _assert_valid_and_exact(ExploitRepeatTileSolver(), _task(inp, out))


def test_exploit_scale_up_slices_back_to_io_shape() -> None:
    inp = np.array([[1, 2], [3, 4]])
    out = np.repeat(np.repeat(inp, 2, axis=0), 2, axis=1)
    _assert_valid_and_exact(ExploitScaleUpSolver(), _task(inp, out))


def test_exploit_scale_down_passes_scalar_pad() -> None:
    inp = np.array([[1, 0, 2, 0], [0, 0, 0, 0], [3, 0, 4, 0], [0, 0, 0, 0]])
    out = inp[::2, ::2]
    _assert_valid_and_exact(ExploitScaleDownSolver(), _task(inp, out))


def test_constants_score_handles_non_positive_cost() -> None:
    assert constants.score(0) == 1.0
    assert constants.score(-5) == 1.0
