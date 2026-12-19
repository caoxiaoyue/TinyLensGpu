"""Check the experiment plans and their compact records without running Nautilus."""

import csv
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = (Path(__file__).resolve().parents[1] / 'pix_src_demo_operator' / 'pipe'
        / 'euclid_examples' / 'slam_with_perturber' / 'experiments')


@pytest.mark.parametrize('group', ['02_injection_recovery', '03_gamma_prior', '04_false_positive'])
def test_experiment_plan(group, tmp_path, monkeypatch):
    directory = ROOT / group
    results = directory / 'results'
    run_dir = tmp_path / 'run'
    script = directory / 'run_experiment.py'
    monkeypatch.setattr(sys, 'argv', [str(script), '--run-dir', str(run_dir)])
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    simulations, searches = [], []

    def invoke(cmd, **kwargs):
        assert kwargs['check']
        if cmd[1].name == 'compare_smooth_residuals.py':
            assert group == '02_injection_recovery' and cmd[2] == run_dir
            return
        data = cmd[cmd.index('--data-dir') + 1]
        name = data.parent.name
        if cmd[1].name == 'sim_euclid.py':
            data.mkdir(parents=True)
            simulations.append(name)
            records = '04_false_positive' if name == 'D_no_subhalo' else '02_injection_recovery'
            truth = ROOT / records / 'results' / f'{name}_truth.json'
            with truth.open() as stream:
                injected = json.load(stream)['subhalo']
            for flag, param in [('--sub-x', 'center_x'), ('--sub-y', 'center_y'), ('--b-sub', 'b_sub')]:
                assert float(cmd[cmd.index(flag) + 1]) == pytest.approx(injected[param])
            return
        assert cmd[1] == ROOT / 'arc_cdf_pipeline.py'
        for stage in ('mass-control', 'perturber-search'):
            assert cmd[cmd.index(f'--{stage}-n-live') + 1] == '500'
            assert cmd[cmd.index(f'--{stage}-n-eff') + 1] == '1500'
        prior = cmd[cmd.index('--comparison-gamma-prior') + 1]
        out = cmd[cmd.index('--out-dir') + 1]
        upstream = out / 'stage_refine_mass.pkl'
        if group == '03_gamma_prior' and prior == 'wide':
            assert '--skip-done' in cmd and upstream.is_file()
            assert not (out / 'stage_mass_control.pkl').exists()
        else:
            assert '--skip-done' not in cmd
        upstream.touch()
        (out / 'stage_mass_control.pkl').touch()
        if name == 'C_max_snr':
            assert cmd[-2:] == ['--stop-after', 'mass-control']
            return
        assert '--mock-recovery' in cmd
        searches.append((name, prior))
        (out / 'perturber_comparison.json').write_bytes((results / f'{name}_{prior}.json').read_bytes())

    monkeypatch.setattr(subprocess, 'run', invoke)
    runpy.run_path(str(script), run_name='__main__')
    with (results / 'comparison.csv').open() as stream:
        expected = [(row['case'], row['prior']) for row in csv.DictReader(stream)]
    assert searches == expected
    assert simulations == list(dict.fromkeys(name for name, _ in expected)) + (
        ['C_max_snr'] if group == '02_injection_recovery' else [])
    assert (run_dir / 'comparison/comparison.csv').read_text() == (results / 'comparison.csv').read_text()


def test_budget_plan_and_archive(tmp_path, monkeypatch):
    directory = ROOT / '05_sampling_budget'
    results = directory / 'results'
    module = runpy.run_path(str(directory / 'run_experiment.py'))
    calls = []

    def invoke(cmd, **kwargs):
        assert kwargs['check']
        if cmd[1].name == 'sim_euclid.py':
            return
        out = cmd[cmd.index('--out-dir') + 1]
        assert cmd[cmd.index('--mass-control-n-live') + 1] == '500'
        for stage in ('mass-control', 'perturber-search'):
            assert cmd[cmd.index(f'--{stage}-n-eff') + 1] == '1500'
        if '--stop-after' in cmd:
            assert cmd[-1] == 'mass-control'
            out.mkdir()
            (out / 'stage_mass_control.pkl').touch()
            return
        assert (out / 'stage_mass_control.pkl').exists() and '--skip-done' in cmd
        prior = 'arc_cdf' if cmd[1].name == 'arc_cdf_pipeline.py' else 'bbox'
        calls.append((prior, int(cmd[cmd.index('--perturber-search-n-live') + 1])))

    monkeypatch.setattr(subprocess, 'run', invoke)
    monkeypatch.setitem(module['main'].__globals__, 'summarize', lambda *args: {'test': True})
    module['main'](tmp_path / 'run')
    assert calls == [('bbox', 500), ('bbox', 1000), ('bbox', 2000), ('arc_cdf', 500)]
    with (results / 'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r['prior'], int(r['live'])) for r in rows] == calls
    fingerprints = set()
    for row in rows:
        name = f"{row['prior']}_{row['live']}"
        with (results / f'{name}.json').open() as stream:
            report = json.load(stream)
        fingerprints.add(report['mass_control']['objective_fingerprint'])
        assert float(row['delta_lnZ']) == pytest.approx(report['delta_log_z'])
        assert (results / f'{name}_posterior.png').is_file()
    assert len(fingerprints) == 1
