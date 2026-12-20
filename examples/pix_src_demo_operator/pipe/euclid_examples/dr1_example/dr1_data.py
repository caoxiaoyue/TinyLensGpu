"""VIS cutouts and image-position diagnostics for the DR1 examples."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits  # type: ignore[import-untyped]
from astropy.wcs import WCS  # type: ignore[import-untyped]


def load_positions(folder: Path):
    path = folder / 'positions.json'
    try:
        with path.open() as stream:
            yx = np.asarray(json.load(stream)['arguments']['values']['array'], dtype=float)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ValueError(f'Cannot read DR1 positions from {path}: {exc}') from exc
    if yx.ndim != 2 or yx.shape[1] != 2 or len(yx) < 2 or not np.isfinite(yx).all():
        raise ValueError(f'Expected at least two finite (y, x) pairs in {path}')
    xy = np.column_stack((yx[:, 1], -yx[:, 0]))
    return dict(positions=xy.tolist(), threshold_arcsec=0.3, min_log_like=-1e10)


def load_lens_data(folder: Path, dpix: float):
    tiles = list(folder.glob('Tile*.fits'))
    if len(tiles) != 1:
        raise ValueError(f'Expected one Tile*.fits in {folder}, found {len(tiles)}')
    with fits.open(tiles[0]) as hdus:
        extensions = {h.name: h for h in hdus if isinstance(h, fits.ImageHDU)}
        for name in ('VIS_BGSUB', 'VIS_RMS'):
            matrix = WCS(extensions[name].header).celestial.pixel_scale_matrix * 3600
            if not np.allclose(matrix, np.diag([-dpix, dpix]), atol=1e-6):
                raise ValueError(f'{name}: unexpected WCS orientation or scale: {matrix}')
        image, noise, psf = (
            np.asarray(extensions[name].data, dtype=np.float64)
            for name in ('VIS_BGSUB', 'VIS_RMS', 'VIS_PSF')
        )
    mask = np.asarray(fits.getdata(folder / 'artefact_binary.fits'))
    for array in (image, noise, psf, mask):
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError(f'Expected finite 2D arrays in {folder}')
    if image.shape[0] != image.shape[1] or image.shape != noise.shape or mask.shape != image.shape:
        raise ValueError('VIS, RMS and artefact maps must share a square grid')
    if np.any(noise <= 0) or not np.isin(mask, (0, 1)).all():
        raise ValueError('Expected positive RMS and a binary artefact mask')
    psf = np.maximum(psf, 0)
    total = psf.sum()
    if total <= 0:
        raise ValueError('PSF has no positive flux')
    print(f'[data] {tiles[0]}: VIS={image.shape}, PSF={psf.shape}, clipped sum={total:.6f}, '
          f'artefact pixels={np.count_nonzero(mask)}')
    return image.astype('f4'), noise.astype('f4'), (psf / total).astype('f4'), mask.astype(bool)


def plot_positions(path, image, dpix, constraint, mass, label):
    """Use the same source-plane mapping and maximum pair separation as the penalty."""
    xy = np.asarray(constraint['positions'])
    beta = np.column_stack(mass.deflection(*xy.T))
    dmax = np.linalg.norm(beta[:, None] - beta[None, :], axis=-1).max()
    threshold = constraint['threshold_arcsec']
    half = image.shape[0] * dpix / 2
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), layout='constrained')
    left.imshow(image, origin='lower', extent=(-half, half, -half, half), cmap='gray',
                vmin=0, vmax=np.percentile(image, 99.8))
    left.set_title('VIS image plane')
    right.set_title(f'Source plane: max separation {dmax:.4f}″ (limit {threshold:.2f}″)')
    right.set_aspect('equal', adjustable='datalim')
    right.margins(0.2)
    for ax, points in ((left, xy), (right, beta)):
        ax.set(xlabel='x (arcsec)', ylabel='y (arcsec)')
        for i, point in enumerate(points):
            color = f'C{i % 10}'
            ax.scatter(*point, s=90, facecolors='none', edgecolors=color, linewidths=1.6)
            ax.annotate(str(i + 1), point, (6, 6), textcoords='offset points', color=color)
    fig.suptitle(label)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'[positions] {label}: max separation={dmax:.5f}″, threshold={threshold:.2f}″')
    return dmax
