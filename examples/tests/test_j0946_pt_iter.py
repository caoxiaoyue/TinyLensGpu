"""J0946 potential-correction assembly without external Refine-Mass products."""

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def demo(examples_dir):
    path = examples_dir / "pix_src_demo_operator/pipe/subhalo_0946/run_pt_iter.py"
    spec = importlib.util.spec_from_file_location("j0946_pt_iter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_solver_selection_keeps_dense_float64_and_de_budget(demo):
    parser = demo.build_parser()
    args = parser.parse_args([])
    assert (args.backend, args.dtype, args.dense_solver) == ("dense", "float64", "auto")
    assert (args.seed, args.de_popsize, args.de_maxiter) == (947, 8, 10)
    assert args.max_iter == 3000
    for name in ("jax", "scipy"):
        args = parser.parse_args(["--dense-solver", name])
        assert args.dense_solver == name


def test_frozen_source_and_auto_strength_bounds_agree_between_dense_solvers(
    demo, monkeypatch, tmp_path
):
    metadata = {
        "dpix": 0.1,
        "nsub": 1,
        "source_n": 3,
        "macro_parameters": {},
        "source_regularization": "zero-order",
        "regularization_geometry": "pixel",
        "adaptive_reg_weighting_scheme": "node",
        "lambda_source": 1.2,
        "adaptive_reg_rho": 1.1,
        "stage_refine_mass_sha256": "synthetic",
    }
    data = {
        "mask": np.zeros((4, 4), dtype=bool),
        "noise_map": np.full((4, 4), 0.1),
        "psf_kernel": np.array([[0.1, 0.8, 0.1]]),
        "source_bbox": (-0.2, 0.2, -0.2, 0.2),
        "lens_subtracted_image": np.arange(16).reshape(4, 4) / 30,
        "source_scale": np.ones(9),
    }
    monkeypatch.setattr(demo, "replay_refine_mass", lambda *_: (metadata, data.copy()))
    monkeypatch.setattr(
        demo,
        "_build_fixed_macro_model",
        lambda _: demo.PhysicalModel(
            lens_mass=[demo.Shear(0.01, -0.02)], lens_light=[], source_light=[]
        ),
    )
    values, limits = [], []
    for name in ("scipy", "jax"):
        problem, _, _, observation, _ = demo.prepare_problem(
            tmp_path,
            tmp_path,
            0.1,
            dense_solver=name,
        )
        assert problem.dense_solver == name
        values.append(observation["initial_source_values"])
        args = demo.build_parser().parse_args(["--dense-solver", name])
        bounds, scales = demo.resolve_log10_bounds(args, metadata, problem)
        assert scales["n_informative_potential_nodes"] > 0
        limits.append(bounds)
    np.testing.assert_allclose(values[0], values[1], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(limits[0], limits[1], atol=1e-11, rtol=1e-11)


def test_de_logs_real_fits_once_and_counts_failures(demo, monkeypatch, tmp_path):
    from dataclasses import dataclass

    @dataclass
    class Info:
        iterations: int = 5
        gn_stationarity: float = 1e-9

    class Problem:
        def fit(self, strengths):
            success = strengths.lambda_source < 50
            return SimpleNamespace(
                log_evidence=10.0 if success else None,
                success=success,
                failure_reason=None if success else "native_optimizer_did_not_succeed",
                chi2=5.0,
                objective=7.0,
                optimizer_info=Info(),
                configuration={"timings": {}, "dense_solver": "jax"},
                determinant_method="full_cholesky",
            )

    def search(evaluate, bounds):
        assert evaluate([0, 1, 2]) == -10
        assert evaluate([0, 1, 2]) == -10
        assert evaluate([1, 2, 3]) == -10
        assert np.isinf(evaluate([2, 3, 4]))
        return SimpleNamespace(
            success=True,
            message="done",
            nfev=4,
            nit=1,
            x=[0, 1, 2],
            fun=-10,
        )

    monkeypatch.setattr(demo, "differential_evolution", search)
    _, _, summary = demo.run_de_search(
        Problem(), np.array([[0, 4]] * 3), tmp_path, de_options={}, fit_options={}
    )
    assert summary["evaluations"] == 3
    assert summary["qualified"] == 2
    assert summary["warm_fit_ms"]["count"] == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "evaluations.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3 and not rows[-1]["qualified"]
    assert all("fit_seconds" in row for row in rows)
    assert all(row["dense_solver"] == "jax" for row in rows)
    assert all(row["determinant_method"] == "full_cholesky" for row in rows)
