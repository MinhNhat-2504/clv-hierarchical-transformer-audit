"""Evaluate both controls against frozen HT+ predictions. No model fitting."""
import json
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd

import evaluate as ev
from noattn import FIELDS, KEYS, NAMES, OUT, ROOT, SITES, SeqNet, fixed_config, run
from review_checks import sign_flip
from robustness import publish

TARGET = 'HT+'


def parameters(model, cfg):
    net = SeqNet('HT' if model == TARGET else 'HT-pool', 0., rfm_dim=12,
                 **{k: v for k, v in cfg.items() if k in ('width', 'layers', 'heads', 'dropout')})
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def predictions(directory, label, d):
    p = pd.read_csv(directory / f'{label}.csv', float_precision='round_trip')
    assert p[KEYS].equals(d[KEYS]) and np.isfinite(p[ev.SEEDS]).all().all()
    for seed in ev.SEEDS:
        saved = np.load(directory / '_parts' / f'{label}_{seed}.npy')
        np.testing.assert_array_equal(saved, p[seed])
    np.testing.assert_array_equal(p[ev.SEEDS].mean(axis=1), p['mean'])
    return p


def score(site):
    path = OUT / site
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv').query('k >= 3').reset_index(drop=True)
    assert not d.duplicated(KEYS).any() and sorted(d.k.unique()) == [3, 3.5, 4, 4.5, 5]
    cfg = {TARGET:fixed_config(site)}
    for label in NAMES:
        cfg[label] = json.loads((path / f'{label}.json').read_text())
    assert cfg[NAMES[0]] == cfg[TARGET] and set(cfg[NAMES[1]]) == set(FIELDS)
    trials = pd.read_csv(path / f'{NAMES[1]}_trials.csv', float_precision='round_trip')
    assert len(trials) == run.TRIALS and trials.number.is_unique and trials.state.eq('COMPLETE').all()
    best, = trials.index[trials.selected]
    assert trials.loc[best, 'value'] == trials.value.min()
    assert all(cfg[NAMES[1]][k] == trials.loc[best, 'params_' + k] for k in FIELDS)
    keep = ['number', 'value', 'selected'] + ['params_' + k for k in FIELDS]
    trials = trials[keep].rename(columns={'value':'val_mae'}).assign(site=site, model=NAMES[1])
    preds = {}
    for label in cfg:
        folder = ROOT / 'preds/rfmplus' / site if label == TARGET else path
        preds[label] = predictions(folder, label, d)
        d[label] = preds[label]['mean']
    rows, seeds = ev.metrics(site, d, preds)
    metrics = pd.DataFrame(rows[:len(preds)]).set_index('model')
    baseline = pd.read_csv(ROOT / 'results/rfmplus_metrics.csv').set_index(['site', 'model'])
    for key in ['MAE', 'RMSE', 'Gini', 'Ratio', 'MAE_nonoverlap']:
        np.testing.assert_allclose(metrics.loc[TARGET, key], baseline.loc[(site, TARGET), key], rtol=1e-10)
    metrics['parameters'] = [parameters(label, cfg[label]) for label in preds]
    assert metrics.loc[TARGET, 'parameters'] == metrics.loc[NAMES[0], 'parameters']
    for k in FIELDS:
        metrics[k] = [cfg[label][k] for label in preds]
    seeds = pd.DataFrame(seeds)
    metrics['seed_sd'] = seeds.groupby('model').MAE.std()
    # Drop the same refit from both sides of each comparison. These are
    # descriptive four-fit ensembles, never candidates for model selection.
    seeds['MAE_without_seed'] = [
        (preds[r.model][[s for s in ev.SEEDS if int(s) != int(r.seed)]].mean(axis=1) - d.y).abs().mean()
        for r in seeds.itertuples()
    ]
    origins = []
    for date, part in d.groupby('date'):
        for label in preds:
            err = part[label] - part.y
            origins.append(dict(site=site, model=label, date=date, k=part.k.iloc[0], n=len(part),
                                MAE=err.abs().mean(), RMSE=np.sqrt((err**2).mean()),
                                Gini=ev.gini(part.y.to_numpy(), part[label].to_numpy()),
                                Ratio=part[label].sum()/part.y.sum()))
    # Two tests in one new family per retailer. Preserve the original trial and refit budgets.
    tests = ev.tests(site, d, target=TARGET, references=NAMES)
    errors = d[list(preds)].sub(d.y, axis=0).abs().groupby(d.id).sum()
    matrix = np.column_stack([errors[TARGET] - errors[ref] for ref in NAMES])
    np.testing.assert_allclose(matrix.sum(0)/len(d), tests.dMAE)
    tests['p_500k'] = sign_flip(matrix, seed=20261225 + SITES.index(site))
    tests['p_holm_500k'] = ev.holm(tests.p_500k.values)
    for key in ['MAE', 'RMSE', 'Gini', 'MAE_nonoverlap']:
        diffs = metrics.loc[TARGET, key] - metrics.loc[list(NAMES), key].to_numpy()
        if key in ['MAE', 'Gini']:
            np.testing.assert_allclose(tests['d' + key], diffs, atol=1e-12)
        else:
            tests['d' + key] = diffs
    return dict(metrics=metrics.reset_index(), seeds=seeds, tests=tests, trials=trials,
                origins=pd.DataFrame(origins))


if __name__ == '__main__':
    publish('noattn', score, ['metrics', 'seeds', 'trials', 'origins', 'tests'])
