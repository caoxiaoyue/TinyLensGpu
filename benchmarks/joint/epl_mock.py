"""Mock lens used by the joint NNLS experiment. All geometry can vary per proposal."""

from importlib import import_module
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = ROOT / "examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light"
sys.path[:0] = [str(ROOT / 'tests'), str(EX)]
import TinyLensGpu  # noqa: F401  Initialize the Caskade backend before the example.
import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits  # type: ignore[import-untyped]
u = import_module('epl_lens_light_utils')
from TinyLensGpu.ObservationModel import FastNNLSOptions, PixelizedImageProbModel
from TinyLensGpu.PhysicalModel import PhysicalModel, GaussianEllipse
from TinyLensGpu.Inference.build_prior import make_prior_transformation
from TinyLensGpu.utils import generate_radial_basis_knots

TRUTH = import_module('sim_data').TRUTH
# Original Cholesky posterior medians from output_single_mixcdf_dense/run_e8zvrp04
MEDIAN = dict(
    theta_E=0.999970,
    gamma=2.312412,
    e1=0.105039,
    e2=0.001062,
    center_x=-0.002745,
    center_y=-0.000642,
    gamma1=0.051330,
    gamma2=0.050396,
    log_lambda_reg=0.296617,
)
BASE = {**TRUTH["mass"], **TRUTH["shear"], "log_lambda_reg": MEDIAN["log_lambda_reg"]}
GEOM = ["e1_g1", "e2_g1", "e1_g2", "e2_g2", "cx_lens", "cy_lens"]
EPS = 1.0e-3


class Joint(PixelizedImageProbModel):
    @ck.forward
    @jax.default_matmul_precision("highest")
    def matrices(self):
        bbox = self._inversion_source_bbox()
        design, _, _, stencil = self._design_terms(bbox)
        reg, scale = self._base_regularization_terms(bbox, source_stencil=stencil)
        assert scale is None
        lam = jnp.exp(jnp.asarray(getattr(self.source_model, 'log_lambda_reg').value))
        pos = self._position_likelihood_penalty_jax()
        return design, reg, lam, pos

    @property
    def names(self):
        return [p.name for p in self.get_dynamic_params()]

    def point(self, kind="truth", delta=0.08, **kwargs):
        p = dict(MEDIAN if kind == "median" else BASE)
        if kind == "weak":
            p["log_lambda_reg"] = np.log(0.001)
        p.update(dict(zip(GEOM, [0.1 - delta, 0, 0.1 + delta, 0, 0, 0])))
        p.update(kwargs)
        return np.array([p[name] for name in self.names], np.float32)

    def nine(self):
        return np.stack(
            [
                self.point(k, d)
                for d in [0.08, 0.02, 0.002]
                for k in ["truth", "median", "weak"]
            ]
        )

    def draw(self, n, seed=1307, mode="near"):
        rng = np.random.default_rng(seed)
        if mode == "prior":
            prior, _ = make_prior_transformation(self)
            return np.asarray(prior(jnp.asarray(rng.random((n, len(self.names))))), np.float32)
        p = dict(
            theta_E=0.002,
            gamma=0.045,
            e1=0.01,
            e2=0.01,
            center_x=0.004,
            center_y=0.004,
            gamma1=0.003,
            gamma2=0.003,
            log_lambda_reg=0.2,
            cx_lens=0.001,
            cy_lens=0.001,
            e1_g1=0.045,
            e2_g1=0.04,
            e1_g2=0.045,
            e2_g2=0.04,
        )
        theta = self.point("median", 0.035) + rng.normal(size=(n, len(p))) * [
            p[k] for k in self.names
        ]
        if mode == "sweep":
            theta[:, self.names.index("log_lambda_reg")] = np.linspace(
                np.log(0.001), np.log(1.0e4), n
            )
        elif mode == "close":
            for k in ["e1", "e2"]:
                a, b = [self.names.index(k + g) for g in ["_g1", "_g2"]]
                theta[:, b] = theta[:, a] + rng.normal(size=n) * np.geomspace(
                    1.0e-9, 1.0e-2, n
                )
        elif mode != "near":
            raise ValueError(mode)
        return theta.astype(np.float32)


def build(
    n=30,
    m=20,
    cls=Joint,
    *,
    image=None,
    eps=EPS,
    static_delta=None,
    geometry_prior="wide",
    smin=0.01,
    smax=3.0,
    options=None,
    single_group=False,
    **extra,
):
    folder = Path(os.environ.get('JOINT_DATA', EX / 'data'))
    im, noise, psf, mask = u.read_data(folder)
    if image is not None:
        im = np.asarray(image, np.float32)
    arc = np.asarray(fits.getdata(folder / "arc_ideal.fits"), np.float32)
    am = u.annular_source_seed(arc, noise, mask)[0]
    pos = u.truth_positions(TRUTH)
    sig = generate_radial_basis_knots(
        dpix=u.DPIX,
        n_sigmas=m,
        log_rmin=np.log10(smin),
        log_rmax=np.log10(smax),
        mode="mge",
    )

    def factory(**kw):
        old = kw["phys_model"]
        lights = []
        if static_delta is None:
            if geometry_prior == "wide":
                cx, cy = [u.uniform_param(k, -0.5, 0.5) for k in GEOM[4:]]
            else:
                cx, cy = [u.gaussian_param(k, 0.0, 0.01, [-0.5, 0.5]) for k in GEOM[4:]]
        else:
            cx = cy = 0.0
        for g, side in enumerate([-1] if single_group else [-1, 1]):
            if static_delta is None:
                if geometry_prior == "wide":
                    e1, e2 = [
                        u.uniform_param(k, -0.5, 0.5) for k in GEOM[2 * g : 2 * g + 2]
                    ]
                else:
                    e1 = u.gaussian_param(GEOM[2 * g], 0.1, 0.12, [-0.5, 0.5])
                    e2 = u.gaussian_param(GEOM[2 * g + 1], 0.0, 0.12, [-0.5, 0.5])
            else:
                e1, e2 = 0.1 + side * static_delta, 0.0
            for s in sig:
                light = GaussianEllipse(
                    sigma=float(s), flux=1.0, center_x=cx, center_y=cy, e1=e1, e2=e2
                )
                for p in [light.flux, light.sigma]:
                    p.to_static()
                if static_delta is not None:
                    for p in [light.center_x, light.center_y, light.e1, light.e2]:
                        p.to_static()
                lights.append(light)
        kw["phys_model"] = PhysicalModel(
            lens_mass=list(old.lens_mass),
            source_light=list(old.source_light),
            lens_light=lights,
        )
        kw.update(
            solver_type="nnls",
            fast_nnls_options=options or FastNNLSOptions(),
            lens_light_regularization=eps,
        )
        return cls(**kw, **extra)

    with patch.object(u, "PixelizedImageProbModel", factory):
        return u.build_joint(
            im,
            noise,
            psf,
            mask,
            am,
            pos,
            truth=TRUTH,
            source_n=n,
            source_grid_type="mixture_cdf",
            adapt_image=arc,
            backend="dense",
        )[0]
