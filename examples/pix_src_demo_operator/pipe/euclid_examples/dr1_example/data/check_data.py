"""Inspect a DR1 cutout: python check_data.py [EUCL-DR1-L015334]."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits  # type: ignore[import-untyped]
from astropy.wcs import WCS  # type: ignore[import-untyped]
from astropy.wcs.utils import proj_plane_pixel_scales  # type: ignore[import-untyped]


def show_image(ax, image, extent, title):
    # Independent display stretch; do not rescale the input arrays.
    low, high = np.nanpercentile(image, [10, 99.95])
    stretched = np.arcsinh((image - low) / (high - low) * 30)
    ax.imshow(stretched, origin='lower', extent=extent, cmap='gray',
              interpolation='nearest', vmin=0, vmax=np.arcsinh(30))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def inspect(folder):
    try:
        meta = json.loads((folder / 'positions_meta.json').read_text())
        positions = json.loads((folder / 'positions.json').read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Cannot read positions in {folder}: {exc}') from exc
    yx = np.asarray(positions['arguments']['values']['array'], dtype=float)
    xy = yx[:, ::-1]  # AutoArray (y, x) -> (x, y), before choosing row direction.
    print(folder.name, meta['status'], 'matches positions_used:',
          np.array_equal(yx, meta['positions_used']))
    mask = np.asarray(fits.getdata(folder / 'artefact_binary.fits'))
    print('Artefact values/counts:', np.unique(mask, return_counts=True))
    with fits.open(folder / (meta['tile'] + '.fits')) as source:
        source.info()
        hdus = {a.name: a for a in source if isinstance(a, fits.ImageHDU)}
        arrays = {name: np.asarray(a.data) for name, a in hdus.items()}
        vis = arrays['VIS_BGSUB']
        rms = arrays['VIS_RMS']
        dx, dy = proj_plane_pixel_scales(WCS(hdus['VIS_BGSUB'].header)) * 3600
        ny, nx = vis.shape
        w, h = nx * dx / 2, ny * dy / 2
        extent = (-w, w, -h, h)
        print('arcsec/pixel:', dx, dy, 'VIS unit:', hdus['VIS_BGSUB'].header['BUNIT'])
        print('Non-finite entries:', sum((~np.isfinite(a)).sum() for a in arrays.values()))
        bands = [name.removesuffix('_BGSUB') for name in hdus if name.endswith('_BGSUB')]
        fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout='constrained')
        for ax, band in zip(axes[:2].flat, bands):
            image = arrays[band + '_BGSUB']
            psf = arrays[band + '_PSF']
            fwhm = hdus[band + '_PSF'].header['FWHM']
            noise = arrays[band + '_RMS']
            print(f'{band}: PSF sum={psf.sum():.6f}, FWHM={fwhm:.4f}, '
                  f'RMS min/median={noise.min():.5g}/{np.median(noise):.5g}')
            show_image(ax, image, extent, band)

        for ax, sign in zip(axes[2, :2], (-1, 1)):
            # FITS row index increases upwards in this origin='lower' display.
            title = 'VIS: row = centre ' + ('−' if sign < 0 else '+') + ' y / scale'
            show_image(ax, vis, extent, title)
            ax.set(xlim=(-2, 2), ylim=(-2, 2))
            print(title)
            for n, (x, y) in enumerate(xy, 1):
                col = round((nx - 1) / 2 + x / dx)
                row = round((ny - 1) / 2 + sign * y / dy)
                print(f'{n}: xy=({x:+.2f},{y:+.2f}) row,col={row},{col} '
                      f'VIS/RMS={vis[row, col]/rms[row, col]:.2f} mask={mask[row, col]:g}')
                ax.scatter(x, sign * y, s=125, facecolors='none', edgecolors='cyan')
                ax.annotate(str(n), (x, sign * y), (7, 6), textcoords='offset points', color='cyan')
        ax = axes[2, 2]
        show_image(ax, vis, extent, 'VIS + mask = 1')
        ax.contour(mask, levels=[0.5], colors='orange', origin='lower', extent=extent)
        ax = axes[2, 3]
        ax.imshow(mask, origin='lower', cmap='gray', vmin=0, vmax=1)
        ax.set(title='Artefact (white = 1)', xticks=[], yticks=[])
        fig.suptitle(f'{folder.name}   |   {2*w:g}″ × {2*h:g}″   |   VIS zoom: 4″ × 4″')
        output = folder.parents[1] / 'output' / (folder.name + '.png')
        output.parent.mkdir(exist_ok=True)
        fig.savefig(output, dpi=150)
        plt.close(fig)
        print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lens', nargs='?', default='EUCL-DR1-L015334')
    inspect(Path(__file__).resolve().parent / parser.parse_args().lens)
