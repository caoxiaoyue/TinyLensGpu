"""Time complete dense fits on one prepared J0946 Refine-Mass observation.

Requires local slam_pipe.py outputs. Run from benchmarks/ with one visible GPU.
Every measurement calls fit directly, including whitening, optimization,
qualification and synchronized result products. No DE score cache is involved.
Repeat --strengths to compare several triples on exactly the same inputs.
Use --replay-evaluations to check every candidate from a completed DE run
once, including failures. The stored scores are ignored.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.pix_src_demo_operator.pipe.subhalo_0946 import run_pt_iter as demo


def measure(problem, strengths, *, allow_failure=False):
    start = perf_counter()
    fit = problem.fit(strengths, backend="dense")
    demo.jax.block_until_ready(
        (fit.log_evidence, fit.nonlinear_model_image, fit.convergence)
    )
    elapsed = perf_counter() - start
    if not fit.success and not allow_failure:
        raise RuntimeError(f"{strengths} failed with {fit.failure_reason}")
    return fit, {
        "qualified": fit.success,
        "failure_reason": fit.failure_reason,
        "wall_ms": 1000 * elapsed,
        "phases_seconds": fit.configuration["timings"],
        "iterations": fit.optimizer_info.iterations,
        "evaluations": fit.optimizer_info.function_evaluations,
        "gn_stationarity": fit.optimizer_info.gn_stationarity,
        "chi2": float(fit.chi2),
        "objective": float(fit.objective),
        "log_evidence": None if fit.log_evidence is None else float(fit.log_evidence),
    }


def series(problem, strengths, repeats):
    _, first = measure(problem, strengths)
    fits, warm = [], []
    for _ in range(repeats):
        fit, row = measure(problem, strengths)
        fits.append(fit)
        warm.append(row)
    return fits, {
        "warmup": first,
        "warm": warm,
        "median_warm_ms": float(demo.np.median([row["wall_ms"] for row in warm])),
    }


def compare(fit, reference):
    np = demo.np
    valid = np.asarray(fit.derivative_valid)
    np.testing.assert_array_equal(valid, reference.derivative_valid)
    np.testing.assert_array_equal(fit.data_active, reference.data_active)
    np.testing.assert_array_equal(fit.noise_active, reference.noise_active)
    kappa = np.asarray(fit.convergence)[valid]
    ref_kappa = np.asarray(reference.convergence)[valid]
    residual = np.asarray(fit.nonlinear_image_active) - np.asarray(
        reference.nonlinear_image_active
    )
    return {
        "delta_log_evidence": float(fit.log_evidence) - float(reference.log_evidence),
        "delta_objective": float(fit.objective) - float(reference.objective),
        "max_abs_delta_kappa": float(np.max(np.abs(kappa - ref_kappa))),
        "same_peak": bool(kappa.argmax() == ref_kappa.argmax()),
        "image_difference_noise_rms": float(
            np.sqrt(np.mean((residual / np.asarray(fit.noise_active)) ** 2))
        ),
    }


def replay(problem, reference, path):
    """Use the logged order, with one cold fit per solver and no score cache."""
    cases = []
    with path.open() as stream:
        for line in stream:
            recorded = json.loads(line)
            strengths = demo.PotentialCorrectionStrengths(**recorded["strengths"])
            fit, case = measure(problem, strengths, allow_failure=True)
            case["strengths"] = recorded["strengths"]
            case["index"] = recorded["index"]
            if reference is not None:
                expected, case["reference"] = measure(
                    reference, strengths, allow_failure=True
                )
                if fit.success and expected.success:
                    case["comparison"] = compare(fit, expected)
            cases.append(case)
            print(f"[replay] {case['index']} {case['wall_ms']:.1f} ms", flush=True)
    if not cases:
        raise ValueError("No evaluations to replay")
    return fit, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=demo.HERE / "data")
    parser.add_argument("--out-dir", type=Path, default=demo.HERE / "output_slam_dense")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument(
        "--dense-solver", choices=("auto", "scipy", "jax"), default="auto"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--strengths", nargs=3, type=float, action="append")
    selection.add_argument("--replay-evaluations", type=Path, metavar="JSONL")
    parser.add_argument(
        "--repeats", type=int, help="Warm repetitions per triple (default 5)"
    )
    parser.add_argument("--max-warm-ms", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--compare-scipy",
        action="store_true",
        help="Also fit each triple with the data-space reference on identical inputs.",
    )
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.replay_evaluations and (
        args.repeats is not None or args.max_warm_ms is not None
    ):
        parser.error("Use --repeats and --max-warm-ms with fixed strengths only")
    start = perf_counter()
    problem, _, metadata, observation, _ = demo.prepare_problem(
        args.data_dir,
        args.out_dir,
        0.1,
        fit_dtype=args.dtype,
        dense_solver=args.dense_solver,
    )
    setup = perf_counter() - start
    reference = None
    if args.compare_scipy:
        reference = demo.LBFGSPotentialCorrection(
            problem.renderer,
            observation["lens_subtracted_image"],
            observation["noise_map"],
            observation["initial_source_values"],
            dense_solver="scipy",
            source_regularization=metadata["source_regularization"],
            regularization_geometry=metadata["regularization_geometry"],
            adaptive_reg_weighting_scheme=metadata["adaptive_reg_weighting_scheme"],
            source_scale=observation["source_scale"],
        )

    if args.replay_evaluations:
        fit, cases = replay(problem, reference, args.replay_evaluations)
    else:
        cases = []
        repeats = args.repeats or 5
        for triple in args.strengths or [(3.0, 1.5e6, 900.0)]:
            strengths = demo.PotentialCorrectionStrengths(*triple)
            fits, case = series(problem, strengths, repeats)
            fit = fits[-1]
            case["strengths"] = triple
            if reference is not None:
                expected, case["reference"] = series(reference, strengths, repeats)
                # Transfer maps and compare only after both timed series.
                for row, actual, baseline in zip(case["warm"], fits, expected):
                    row["comparison"] = compare(actual, baseline)
                case["speedup"] = (
                    case["reference"]["median_warm_ms"] / case["median_warm_ms"]
                )
            print(f"[warm] {triple} median {case['median_warm_ms']:.1f} ms", flush=True)
            cases.append(case)

    report = {
        "device": demo.jax.devices()[0].device_kind,
        "jax": demo.jax.__version__,
        "refit_input": metadata["stage_refine_mass_sha256"],
        "configuration": {k: v for k, v in fit.configuration.items() if k != "timings"},
        "determinant": fit.determinant_method,
        "setup_seconds": setup,
        "cases": cases,
    }
    if args.output:
        demo.write_json(args.output, report)
    print(json.dumps(demo.json_safe(report), indent=2, allow_nan=False))
    if args.max_warm_ms is not None:
        slowest = max(c["median_warm_ms"] for c in cases)
        if slowest > args.max_warm_ms:
            raise SystemExit(f"Median {slowest:.1f} ms exceeds {args.max_warm_ms:g} ms")


if __name__ == "__main__":
    main()
