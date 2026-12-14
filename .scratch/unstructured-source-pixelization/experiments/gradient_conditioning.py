"""FP64 spectra of the physical priors underlying the small gradient replays."""

import jax
import numpy as np
from gradients import build

from TinyLensGpu.utils.inversion.graph_energy import graph_precision
from TinyLensGpu.utils.inversion.mls_energy import mls_precision
from TinyLensGpu.utils.lensing import UnstructuredConfig


def condition(case):
    model = build(case, "dense", True)
    result, diag = model.evaluate_with_diagnostics(model.get_values())
    ramp = case.startswith("rho")
    config = UnstructuredConfig(
        reg_bandwidth_scale=8 if ramp or case.endswith("wide") else 3,
        first_order_damping=0.1 if case.endswith(("wide", "stable")) else 0.001,
        max_reg_neighbors=16,
        chunk_size=16,
    )
    prior = mls_precision if "mls" in case else graph_precision
    scale = diag.regularization_scale if ramp else None
    r = np.asarray(prior(result.source_grid, config, scale=scale).matrix())
    strength = 2.5 if ramp else 25
    shift = 2 * np.log(scale).sum() if ramp else 0
    np.testing.assert_allclose(
        np.linalg.slogdet(strength * r)[1] - shift, diag.scaled_prior_logdet, atol=1e-6
    )
    d = np.sqrt(np.diag(r))
    print(case, np.linalg.cond(r), np.linalg.cond(r / d[:, None] / d), flush=True)


if __name__ == "__main__":
    with jax.experimental.enable_x64():
        for name in [
            "sourcegraph",
            "sourcegraphwide",
            "sourcemls",
            "sourcemlswide",
            "rhoweak",
            "rhostable",
        ]:
            condition(name)
