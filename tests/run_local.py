"""Run the core smoke tests or selected pytest targets with a local JAX cache."""

import os
from pathlib import Path
import subprocess
import sys


SMOKE_TESTS = (
    "tests/test_mass_profile.py::TestSIS::test_matches_independent_analytic_deflection",
    "tests/test_ellipticity_autodiff.py::test_sie_circular_ellipticity_jacobian_has_physical_slope",
    "tests/test_integration.py::test_image_prob_model_forward_model_linear_matches_simulator_forward",
    "tests/test_pixelized_inversion.py::test_bayesian_evidence_returns_finite_scalar_for_tiny_problem",
    "tests/test_pixelized_operator.py::test_matrix_vs_operator_source_consistency",
    "tests/test_potential_correction_rendering.py::test_render_subtracts_physical_correction_from_macro_source_coordinates",
    "tests/test_prior.py::TestMakePriorTransformation::test_inference_adapter_supports_scalar_and_batch_shapes",
)

_DISABLED_CACHE_VALUES = {"0", "f", "false", "n", "no", "off"}

# Common pytest / xdist / cov options that consume the following CLI token as a
# non-target value (not a test file or node ID).
_VALUE_OPTIONS = {
    "-c",
    "-k",
    "-m",
    "-n",
    "-o",
    "-p",
    "-r",
    "-W",
    "--basetemp",
    "--capture",
    "--color",
    "--confcutdir",
    "--cov",
    "--cov-config",
    "--cov-fail-under",
    "--cov-report",
    "--dist",
    "--durations",
    "--durations-min",
    "--ignore",
    "--ignore-glob",
    "--import-mode",
    "--junitxml",
    "--log-cli-level",
    "--log-file",
    "--log-level",
    "--maxfail",
    "--numprocesses",
    "--override-ini",
    "--rootdir",
    "--tb",
    "--tx",
}


def _cache_disabled() -> bool:
    return (
        os.environ.get("JAX_ENABLE_COMPILATION_CACHE", "").strip().lower()
        in _DISABLED_CACHE_VALUES
    )


def _normalize_target(arg: str, orig_cwd: Path, repo_root: Path, tests_dir: Path) -> str:
    if not arg:
        return arg
    path_part, sep, rest = arg.partition("::")

    cwd_candidate = (orig_cwd / path_part).resolve()
    if cwd_candidate.exists():
        try:
            rel = cwd_candidate.relative_to(repo_root)
        except ValueError:
            return f"{cwd_candidate}{sep}{rest}"
        return f"{rel}{sep}{rest}"

    if (repo_root / path_part).exists():
        return arg

    if (tests_dir / path_part).exists():
        return f"{Path('tests') / path_part}{sep}{rest}"

    return arg


def _normalize_args(raw_args: list[str], orig_cwd: Path, repo_root: Path, tests_dir: Path) -> list[str]:
    normalized = []
    expect_value = False
    after_double_dash = False
    for arg in raw_args:
        if expect_value:
            normalized.append(arg)
            expect_value = False
            continue
        if not after_double_dash:
            if arg == "--":
                after_double_dash = True
                normalized.append(arg)
                continue
            if arg == "--deselect":
                normalized.append(arg)
                # Keep normalizing the following node ID.
                continue
            if arg.startswith("--deselect="):
                _, _, target = arg.partition("=")
                normalized.append(
                    f"--deselect={_normalize_target(target, orig_cwd, repo_root, tests_dir)}"
                )
                continue
            if arg.startswith("-"):
                normalized.append(arg)
                if "=" not in arg and arg in _VALUE_OPTIONS:
                    expect_value = True
                continue
        normalized.append(_normalize_target(arg, orig_cwd, repo_root, tests_dir))
    return normalized


def main():
    if not _cache_disabled():
        if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
            cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            cache_dir = (cache_home / "tinylensgpu" / "jax").resolve()
            try:
                cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            except OSError as error:
                print(f"Could not create the local JAX cache: {error}", file=sys.stderr)
            else:
                os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)

        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    orig_cwd = Path.cwd().resolve()
    tests_dir = Path(__file__).resolve().parent
    repo_root = tests_dir.parent
    raw_targets = sys.argv[1:]
    if raw_targets:
        targets = _normalize_args(raw_targets, orig_cwd, repo_root, tests_dir)
    else:
        targets = list(SMOKE_TESTS)

    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "pytest", "-q", *targets],
            cwd=repo_root,
        )
    )


if __name__ == "__main__":
    main()
