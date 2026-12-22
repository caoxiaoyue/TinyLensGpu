# Euclid VIS examples

Run commands from the selected directory in the `tinylens_gpu` environment.

| Pipeline | Use case | Entry point |
| --- | --- | --- |
| [minimal](minimal/README.md) | Fit observed Euclid DR1 data or run a self-contained mock. | `python euclid_dr1_pipe.py --mock --fast --stop-after b` |
| [slam_no_perturber](slam_no_perturber/README.md) | Fit a smooth Euclid VIS-like mock with SLaM. | `python euclid_slam_pipe.py` |
| [slam_with_perturber](slam_with_perturber/README.md) | Fit a mock with an injected Pseudo-Jaffe subhalo and assess recovery. | `python euclid_slam_pipe.py` |

For either SLaM example, run `python sim_euclid.py` first if you need to generate the mock. Each directory has its own `data/` and outputs. See the [matched comparison](slam_with_perturber/README.md#matched-comparison) for Mass-Control, Perturber-Search and mock recovery.
