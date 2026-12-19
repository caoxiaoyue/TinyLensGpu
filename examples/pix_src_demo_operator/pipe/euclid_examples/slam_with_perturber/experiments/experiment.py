"""Shared orchestration for the matched dense Euclid experiments."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT.parent
# Image-plane x, y and Pseudo-Jaffe strength (arcsec). D has no physical center.
INJECTIONS = {
    'Original': (-0.55, -0.55, 0.05),
    'A_arc_center': (-0.65, -0.65, 0.05),
    'B_arc_peak': (-0.75, -0.55, 0.05),
    'C_max_snr': (-0.45, -0.45, 0.05),
    'D_no_subhalo': (-0.75, -0.55, 0.0),
}
OUTPUT = {'refined': 'output_slam_dense', 'wide': 'output_slam_dense_wide_gamma'}


def fit(case, prior, *, search):
    data = case / 'data'
    if not data.exists():
        x, y, b = INJECTIONS[case.name]
        subprocess.run([sys.executable, DEMO / 'sim_euclid.py', '--data-dir', data,
                        '--sub-x', str(x), '--sub-y', str(y), '--b-sub', str(b)], check=True)
    out = case / OUTPUT[prior]
    out.mkdir()
    command = [sys.executable, ROOT / 'arc_cdf_pipeline.py', '--data-dir', data,
               '--out-dir', out, '--backend', 'dense', '--pixel-solver', 'cholesky',
               '--comparison-gamma-prior', prior,
               '--mass-control-n-live', '500', '--mass-control-n-eff', '1500',
               '--perturber-search-n-live', '500', '--perturber-search-n-eff', '1500']
    # Pair the two B fits on exactly the same upstream inference, not just the same image.
    previous = case / OUTPUT['refined']
    if prior == 'wide' and previous.is_dir():
        for stage in ('init_mass', 'arc_mask', 'pix_src_1', 'pix_src_2', 'lens_light', 'refine_mass'):
            for path in previous.glob(f'stage_{stage}*'):
                shutil.copy2(path, out)
        command.append('--skip-done')
    command += ['--mock-recovery'] if search else ['--stop-after', 'mass-control']
    print(f'Fitting {case.name}, {prior}: {out}', flush=True)
    with (out / 'run.log').open('x') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)


def summarize(run_dir, fits, dest):
    """Extract small records from completed searches, without loading checkpoints."""
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, prior in fits:
        out = run_dir / name / OUTPUT[prior]
        report = out / 'perturber_comparison.json'
        try:
            with report.open() as stream:
                result = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f'Cannot read completed search: {report}') from exc
        control, search = result['mass_control'], result['perturber_search']
        if search['joint_position_prior']['kind'] != 'uniform_arc_area_v1':
            raise ValueError(f'Historical experiments require the arc CDF: {report}')
        bounds = [stage['prior_edge_report']['gamma'] for stage in (control, search)]
        intervals = [(g['lo'], g['hi']) for g in bounds]
        if intervals[0] != intervals[1] or (intervals[0] == (1.3, 2.8)) != (prior == 'wide'):
            raise ValueError(f'Unexpected gamma prior in {report}: {intervals}')
        med = search['medians']
        rows.append(dict(case=name, prior=prior, gamma_lo=intervals[0][0], gamma_hi=intervals[0][1],
                         control_lnZ=control['log_z'], search_lnZ=search['log_z'],
                         delta_lnZ=result['delta_log_z'], delta_chi2=control['chi2'] - search['chi2'],
                         control_gamma=control['medians']['gamma'], search_gamma=med['gamma'],
                         b_sub=med['b_sub'], x=med['center_x_subhalo'], y=med['center_y_subhalo']))
        shutil.copyfile(report, dest / f'{name}_{prior}.json')
    with (dest / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(script, fits, *, compare_residuals=False):
    directory = Path(script).resolve().parent
    parser = argparse.ArgumentParser(description=f'Reproduce {directory.name} in a fresh directory')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs' / directory.name)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    for name, prior in fits:
        fit(run_dir / name, prior, search=True)
    if compare_residuals:
        fit(run_dir / 'C_max_snr', 'refined', search=False)
        subprocess.run([sys.executable, directory / 'compare_smooth_residuals.py', run_dir], check=True)
    summarize(run_dir, fits, run_dir / 'comparison')
