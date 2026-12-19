"""Check the experiment plans and their compact records without running Nautilus."""

import csv
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = (Path(__file__).resolve().parents[1] / 'pix_src_demo_operator' / 'pipe'
        / 'euclid_examples_with_perturber' / 'experiments')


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
        assert cmd[1].name == 'euclid_slam_pipe.py'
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
