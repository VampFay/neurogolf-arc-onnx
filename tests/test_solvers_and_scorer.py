"""Deterministic unit tests for NeuroGolf scoring, DSL transforms, and ONNX checks."""
from __future__ import annotations

import math
import types
import zipfile

import numpy as np
import onnx
import onnx.helper
import pytest
from onnx import TensorProto

from neurogolf import arc_data, constants, dsl, faithful_scorer, validator
from neurogolf.exploit_solvers import (
    ExploitColorSwapSolver,
    ExploitCropSolver,
    ExploitFlipSolver,
    ExploitIdentitySolver,
    ExploitMirrorConcatSolver,
)


def _make_task(pairs: list[tuple[list[list[int]], list[list[int]]]]) -> dict:
    """Build an in-memory ARC task dictionary from (input, output) grid pairs."""
    return {
        "train": [{"input": inp, "output": out} for inp, out in pairs[:-1]]
        if len(pairs) > 1
        else [{"input": pairs[0][0], "output": pairs[0][1]}],
        "test": [{"input": pairs[-1][0], "output": pairs[-1][1]}],
    }


def _task_points(cost: int, held_out_fraction: float = 1.0) -> float:
    return max(1.0, 25.0 - math.log(cost)) * held_out_fraction


class TestScorerMath:
    """Verify faithful_scorer and competition scoring math."""

    @pytest.mark.parametrize(
        ("cost", "held_out", "expected"),
        [
            (1, 1.0, 25.0),
            (10, 1.0, 25.0 - math.log(10)),
            (100, 0.5, (25.0 - math.log(100)) * 0.5),
            (10**12, 1.0, 1.0),
            (10**12, 0.75, 0.75),
        ],
    )
    def test_scoring_formula_and_floor(self, cost: int, held_out: float, expected: float) -> None:
        base = constants.score(cost)
        assert math.isclose(base, max(1.0, 25.0 - math.log(cost)), rel_tol=1e-12)
        assert math.isclose(base * held_out, expected, rel_tol=1e-12)
        assert math.isclose(_task_points(cost, held_out), expected, rel_tol=1e-12)

    def test_compute_cost_fallback_without_onnx_tool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(faithful_scorer, "_HAS_ONNX_TOOL", False)
        model = dsl.color_map({1: 2})
        info = faithful_scorer.compute_cost(model)

        expected_params = 100  # 10 x 10 x 1 x 1 conv weight
        expected_bytes = len(model.SerializeToString())
        expected_cost = expected_params + expected_bytes
        assert info["params"] == expected_params
        assert info["file_bytes"] == expected_bytes
        assert info["cost"] == expected_cost
        assert math.isclose(
            info["score"],
            max(1.0, 25.0 - math.log(expected_cost)),
            rel_tol=1e-12,
        )

    def test_compute_cost_with_mocked_onnx_tool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_model_profile(model: onnx.ModelProto, mcfg: dict | None = None) -> None:
            print("Total  0  1  0")

        fake_mod = types.SimpleNamespace(model_profile=fake_model_profile)
        monkeypatch.setattr(faithful_scorer, "_HAS_ONNX_TOOL", True)
        monkeypatch.setattr(faithful_scorer, "onnx_tool", fake_mod, raising=False)

        model = dsl.identity()
        info = faithful_scorer.compute_cost(model)
        assert info["params"] == 0
        assert info["memory_bytes"] == 1
        assert info["cost"] == 1
        assert math.isclose(info["score"], 25.0, rel_tol=1e-12)
        assert info["file_bytes"] == len(model.SerializeToString())

    def test_validate_submission_zip(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(faithful_scorer, "_HAS_ONNX_TOOL", False)
        zip_path = tmp_path / "submission.zip"
        m1 = dsl.identity()
        m2 = dsl.color_map({1: 2})
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("task001.onnx", m1.SerializeToString())
            zf.writestr("task002.onnx", m2.SerializeToString())
            zf.writestr("bad.onnx", b"not-a-valid-onnx-proto")

        summary = faithful_scorer.validate_submission(zip_path)
        assert summary["n_files"] == 3
        assert summary["n_ok"] == 2
        assert summary["n_fail"] == 1
        assert "error" in summary["results"]["bad.onnx"]
        expected_total = (
            faithful_scorer.compute_cost(m1)["score"]
            + faithful_scorer.compute_cost(m2)["score"]
        )
        assert math.isclose(summary["total_score"], expected_total, rel_tol=1e-12)


class TestDSLAndGridTransforms:
    """Verify arc_data encoding and dsl.py ONNX grid transformations."""

    def test_onehot_roundtrip(self) -> None:
        grid = [[0, 1, 9], [2, 5, 3]]
        oh = arc_data.grid_to_onehot(grid)
        assert oh.shape == constants.IO_SHAPE
        assert oh.dtype == np.float32
        restored = arc_data.onehot_to_grid(oh, 2, 3)
        assert restored == grid

    def test_identity_transform(self) -> None:
        grid = [[1, 2], [3, 0]]
        task = _make_task([(grid, grid)])
        model = dsl.identity()
        ev = validator.evaluate_model(model, task)
        assert ev["structural_ok"]
        assert ev["functional_ok"]
        assert ev["eligible_for_points"]

    def test_color_map_and_replace_color(self) -> None:
        inp = [[0, 1, 2], [2, 1, 0]]
        expected = [[0, 4, 5], [5, 4, 0]]
        task = _make_task([(inp, expected)])
        model = dsl.color_map({1: 4, 2: 5})
        ev = validator.evaluate_model(model, task)
        assert ev["structural_ok"]
        assert ev["functional_ok"]

        replaced = dsl.replace_color(1, 7)
        out = validator.run_model(replaced, [[1, 2], [0, 1]])
        assert arc_data.onehot_to_grid(out, 2, 2) == [[7, 2], [0, 7]]

    def test_chain_transforms(self) -> None:
        model = dsl.chain([dsl.color_map({1: 2}), dsl.replace_color(2, 6)])
        onnx.checker.check_model(model)
        out = validator.run_model(model, [[0, 1], [2, 3]])
        assert arc_data.onehot_to_grid(out, 2, 2) == [[0, 6], [6, 3]]

    def test_constant_grid(self) -> None:
        target = [[3, 4], [5, 6]]
        task = _make_task([([[0, 0], [0, 0]], target), ([[9, 9], [9, 9]], target)])
        model = dsl.constant_grid(target)
        ev = validator.evaluate_model(model, task)
        assert ev["structural_ok"]
        assert ev["functional_ok"]

    def test_mask_apply_and_argmax(self) -> None:
        masked = dsl.mask_apply(2)
        onnx.checker.check_model(masked)
        out = validator.run_model(masked, [[1, 2], [2, 3]])
        # At cells without color 2, all channels are 0 so argmax returns 0
        assert arc_data.onehot_to_grid(out, 2, 2) == [[0, 2], [2, 0]]

        cleaned = dsl.chain([dsl.color_map({1: 3}), dsl.argmax_over_channels()])
        onnx.checker.check_model(cleaned)
        out_clean = validator.run_model(cleaned, [[1, 0], [2, 1]])
        assert arc_data.onehot_to_grid(out_clean, 2, 2) == [[3, 0], [2, 3]]

    def test_conv_stack(self) -> None:
        w = np.zeros((constants.NUM_COLORS, constants.NUM_COLORS, 1, 1), dtype=np.float32)
        for c in range(constants.NUM_COLORS):
            w[c, c, 0, 0] = 2.0
        w[8, 1, 0, 0] = 5.0
        model = dsl.conv_stack([(w, None, "relu")])
        onnx.checker.check_model(model)
        out = validator.run_model(model, [[1, 2], [0, 1]])
        assert arc_data.onehot_to_grid(out, 2, 2) == [[8, 2], [0, 8]]


_FULL_GRID = [[(r * 3 + c) % 10 for c in range(30)] for r in range(30)]


class TestONNXValidationAndSolvers:
    """Verify onnx.checker, structural checks, and exploit solvers."""

    @pytest.mark.parametrize(
        ("solver", "pairs"),
        [
            (ExploitIdentitySolver(), [([[1, 2], [3, 4]], [[1, 2], [3, 4]])]),
            (ExploitFlipSolver(), [(_FULL_GRID, [list(reversed(row)) for row in _FULL_GRID])]),
            (ExploitFlipSolver(), [(_FULL_GRID, list(reversed(_FULL_GRID)))]),
            (ExploitColorSwapSolver(), [([[1, 2], [2, 1]], [[2, 1], [1, 2]])]),
            (ExploitCropSolver(), [([[1, 2, 3], [4, 5, 6]], [[1, 2], [4, 5]])]),
            (ExploitMirrorConcatSolver(), [([[1, 2], [3, 4]], [[1, 2, 2, 1], [3, 4, 4, 3]])]),
        ],
    )
    def test_exploit_solvers_pass_onnx_checker_and_ort(
        self, solver, pairs: list[tuple[list[list[int]], list[list[int]]]]
    ) -> None:
        task = _make_task(pairs)
        model = solver.attempt(task)
        assert model is not None
        onnx.checker.check_model(model)
        ok, msg = dsl.validate_model_structure(model)
        assert ok, msg
        ev = validator.evaluate_model(model, task)
        assert ev["eligible_for_points"]

    def test_structural_check_rejects_banned_op_and_dynamic_shape(self) -> None:
        body = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["x"], ["y"])],
            "body",
            [onnx.helper.make_tensor_value_info("iter", TensorProto.INT64, [])],
            [onnx.helper.make_tensor_value_info("cond_out", TensorProto.BOOL, [])],
        )
        loop_node = onnx.helper.make_node("Loop", ["m", "c"], ["out"], body=body)
        graph = onnx.helper.make_graph(
            [loop_node],
            "bad",
            [onnx.helper.make_tensor_value_info(constants.INPUT_NAME, TensorProto.FLOAT, list(constants.IO_SHAPE))],
            [onnx.helper.make_tensor_value_info(constants.OUTPUT_NAME, TensorProto.FLOAT, list(constants.IO_SHAPE))],
        )
        banned_model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        ok, msg = validator.structural_check(banned_model)
        assert not ok
        assert "Banned ops" in msg

        dyn_graph = onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", [constants.INPUT_NAME], [constants.OUTPUT_NAME])],
            "dyn",
            [onnx.helper.make_tensor_value_info(constants.INPUT_NAME, TensorProto.FLOAT, ["N", 10, 30, 30])],
            [onnx.helper.make_tensor_value_info(constants.OUTPUT_NAME, TensorProto.FLOAT, list(constants.IO_SHAPE))],
        )
        dyn_model = onnx.helper.make_model(dyn_graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        ok_dyn, msg_dyn = validator.structural_check(dyn_model)
        assert not ok_dyn
        assert "Dynamic shapes" in msg_dyn
