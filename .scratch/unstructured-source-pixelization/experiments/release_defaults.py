"""Issue 30 controls with only unstructured placement and prior method selected."""

import argparse
import json
from dataclasses import asdict
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from TinyLensGpu.utils.lensing import UnstructuredConfig


def source(*, full_width):
    from benchmarks.source_recovery import (
        LENSES,
        METHODS,
        SCENES,
        bind,
        build,
        mock,
        recover,
    )

    def preflight(model):
        @jax.jit
        def check(anchors):
            with bind(model.sim_obj.grid_builder, anchors=anchors):
                return model.grid_diagnostics(jnp.array([0.56, 0.0]))

        return check

    checks = {}
    for lens, side, scene, sigma, seed, method in product(
        LENSES, (12, 18), SCENES, (0.015, 0.04), (41, 42, 43), METHODS[2:]
    ):
        placement, prior = method.split("_")
        config = UnstructuredConfig(weighting=placement, power=2, first_order_method=prior)
        settings = asdict(config)
        settings["anchor_seed"] = settings.pop("seed")
        if full_width:
            settings.update(max_neighbors=side**2, max_reg_neighbors=side**2)
        signal, light = mock(scene, lens)
        ref = signal + np.random.default_rng(seed).normal(size=signal.shape) * sigma
        model = build(ref + light, sigma, ref, lens, side, method, **settings)
        key = lens, side, method
        if key not in checks:
            checks[key] = preflight(model)
        stats = checks[key](model.sim_obj.grid_builder.anchors)
        if stats["valid"]:
            row = recover(scene, lens, sigma, seed, side, method, **settings)
        else:
            row = {
                k: v.item()
                for k, v in stats.items()
                if "overflow" in k or k.startswith("max_reg")
            }
            row.update(
                status="overflow"
                if any(v for k, v in row.items() if "overflow" in k)
                else "coverage",
                missing=int(stats["uncovered_rays"]),
            )
        print(
            json.dumps(
                dict(
                    scene=scene,
                    lens=lens,
                    sigma=sigma,
                    seed=seed,
                    side=side,
                    method=method,
                    **row,
                ),
                allow_nan=False,
            ),
            flush=True,
        )


def gradients():
    from gradient_report import report
    from gradients import run

    for prior in ("graph", "mls"):
        case = f"epl{prior}defaults"
        for backend in ("dense", "default"):
            rows = []
            for bits in (64, 32):
                with jax.experimental.enable_x64(bits == 64):
                    (row,) = run(case, backend, bits == 64)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    rows.append(row)
                jax.clear_caches()
            if backend == "dense":
                dense = rows[0]
            print(case, backend, report(*rows, dense), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", choices=["source", "resized", "gradients", "SIS", "SIE", "EPL"]
    )
    study = parser.parse_args().study
    if study == "gradients":
        gradients()
    else:
        with jax.experimental.enable_x64():
            if study in ("source", "resized"):
                source(full_width=study == "resized")
            else:
                from mass_study import design, run

                run(
                    (c for c in design(study) if c.method in ("graph", "mls")),
                    defaults=True,
                )
