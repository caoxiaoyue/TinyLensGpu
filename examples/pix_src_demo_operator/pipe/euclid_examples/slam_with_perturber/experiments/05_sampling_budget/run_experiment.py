"""Reproduce four B searches on one shared seven-stage fit."""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
DEMO = EXPERIMENTS.parent
CASES = [('bbox', 500), ('bbox', 1000), ('bbox', 2000), ('arc_cdf', 500)]


def summarize(out, log, prior, live, dest):
    """Read trusted local search output and export only compact diagnostics."""
    from TinyLensGpu.example_support import StageStorageConfig, load_stage

    name = f'{prior}_{live}'
    report = out / 'perturber_comparison.json'
    try:
        with report.open() as stream:
            result = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f'Invalid search report: {report}') from exc
    control, search = result['mass_control'], result['perturber_search']
    position = search['joint_position_prior']
    kind = 'uniform_arc_bbox_v1' if prior == 'bbox' else 'uniform_arc_area_v1'
    if position['kind'] != kind or result['comparison_gamma_prior'] != 'wide':
        raise ValueError(f'Unexpected prior for {name}')
    storage = StageStorageConfig(output_dir=out, include_schema=True)
    search_payload = load_stage(storage, 'perturber_search')
    for stage, expected, payload in [('mass_control', 500, load_stage(storage, 'mass_control')),
                                     ('perturber_search', live, search_payload)]:
        objective = payload['extra']['objective']
        sampling = objective['sampling']
        if (sampling['n_live'], sampling['n_eff']) != (expected, 1500):
            raise ValueError(f'Unexpected {stage} budget for {name}')
        if objective['fingerprint'] != result[stage]['objective_fingerprint']:
            raise ValueError(f'Mismatched {stage} checkpoint for {name}')
    samples = search_payload['samples']
    x, y = (samples[:, search_payload['param_names'].index(f'center_{axis}_subhalo')] for axis in 'xy')
    weights = search_payload['weights'].ravel()
    distance = np.hypot(x + .75, y + .55)
    elapsed = re.search(r'\[perturber_search\] Sampling finished in ([\d.]+) s', log.read_text())
    if elapsed is None:
        raise ValueError(f'Search timing missing in {log}')
    shutil.copyfile(report, dest / f'{name}.json')
    shutil.copyfile(out / 'perturber_posterior.png', dest / f'{name}_posterior.png')
    med = search['medians']
    return dict(prior=prior, live=live, target_eff=1500, seconds=float(elapsed[1]),
                area_arcsec2=position['area_arcsec2'], delta_lnZ=result['delta_log_z'],
                delta_chi2=control['chi2'] - search['chi2'], gamma=med['gamma'],
                b_sub=med['b_sub'], x=med['center_x_subhalo'], y=med['center_y_subhalo'],
                within_01=np.average(distance < .1, weights=weights),
                within_02=np.average(distance < .2, weights=weights))


def write_table(dest, rows):
    with (dest / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    data, base, dest = root / 'data', root / 'control', root / 'results'
    dest.mkdir()
    subprocess.run([sys.executable, DEMO / 'sim_euclid.py', '--data-dir', data,
                    '--sub-x', '-0.75', '--sub-y', '-0.55', '--b-sub', '0.05'], check=True)
    shared = ['--data-dir', data, '--backend', 'dense', '--pixel-solver', 'cholesky',
              '--comparison-gamma-prior', 'wide', '--mass-control-n-live', '500',
              '--mass-control-n-eff', '1500', '--perturber-search-n-eff', '1500']
    pipeline = DEMO / 'euclid_slam_pipe.py'
    subprocess.run([sys.executable, pipeline, *shared, '--out-dir', base,
                    '--stop-after', 'mass-control'], check=True)
    rows = []
    for prior, live in CASES:
        out = root / f'{prior}_{live}'
        shutil.copytree(base, out)
        script = pipeline if prior == 'bbox' else EXPERIMENTS / 'arc_cdf_pipeline.py'
        log = out / 'search.log'
        print(f'Running {out.name}: {log}', flush=True)
        with log.open('x') as stream:
            subprocess.run([sys.executable, script, *shared, '--out-dir', out, '--skip-done',
                            '--mock-recovery', '--perturber-search-n-live', str(live)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        for path in base.glob('stage_*'):
            if path.suffix in ('.pkl', '.fits', '.json') and path.read_bytes() != (out / path.name).read_bytes():
                raise RuntimeError(f'Upstream checkpoint changed: {out / path.name}')
        rows.append(summarize(out, log, prior, live, dest))
    write_table(dest, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=EXPERIMENTS / 'runs/05_sampling_budget')
    main(parser.parse_args().run_dir.resolve())
