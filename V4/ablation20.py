"""Attention ablation with 20 training seeds: attention (yes/no) x settings (own/control).

check  CPU: initial weights of HT and HT-pool. GPU: refit HT+_own seed 17 and compare it with the saved forecast.
       Writes preds/ablation20/check.json, which decides per dataset whether the 15 earlier forecasts are reused.
train  fit the missing forecasts (65 per dataset when the earlier ones are reused, otherwise 80).
score  results/ablation20_{metrics,seeds,contrasts}.csv from saved forecasts (CPU).
Run check and score directly. Run train through retry.sh.
"""
import argparse
import json
import os
import shutil
import sys
import time

if 'score' in sys.argv[1:2]:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'          # an empty value does not hide the GPU on Windows

import numpy as np
import pandas as pd

import evaluate as ev
from extra_checks import gini_diff, model_scores, point, two_way
from models import SeqNet
from noattn import FIELDS, fixed_config
from robustness import FEATURES, KEYS, ROOT, SITES, predict, publish, run, save_frame, torch

OUT = ROOT / 'preds' / 'ablation20'
SEEDS = [int(s) for s in run.SEEDS] + list(range(1001, 1016))
CELLS = {'HT+_own': ('HT', 'own'), 'control_own': ('HT-pool', 'own'),
         'HT+_ctrl': ('HT', 'ctrl'), 'control_ctrl': ('HT-pool', 'ctrl')}
SAVED = {'HT+_own': ('rfmplus', 'HT+'), 'control_own': ('noattn', 'HT-pool'),
         'control_ctrl': ('noattn', 'HT-pool-tuned')}
CONTRASTS = {'A': ('HT+_own', 'control_own'), 'B': ('HT+_ctrl', 'control_ctrl'), 'C': ('HT+_own', 'control_ctrl')}
TOLERANCE = 0.01                                       # rounding noise alone moves single UK fits by up to about 1%


def configs(site):
    own = fixed_config(site)
    ctrl = json.loads((ROOT / 'preds/noattn' / site / 'HT-pool-tuned.json').read_text())
    assert set(ctrl) == set(FIELDS)
    return {'HT+_own': own, 'control_own': own, 'HT+_ctrl': dict(ctrl, heads=own['heads']), 'control_ctrl': ctrl}


def build(name, site, seed):
    cfg = {k: v for k, v in configs(site)[name].items() if k in ('width', 'layers', 'heads', 'dropout')}
    torch.manual_seed(seed)
    return SeqNet(CELLS[name][0], 0., rfm_dim=len(FEATURES), **cfg)


def parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def renamed(name):
    for a, b in {'.layers.': '.', 'self_attn.in_proj_weight': 'weight', 'self_attn.in_proj_bias': 'bias',
                 'self_attn.out_proj': 'out'}.items():
        name = name.replace(a, b)
    return name


def check_init():
    for site in SITES:
        for a, b in [('HT+_own', 'control_own'), ('HT+_ctrl', 'control_ctrl')]:
            for seed in SEEDS:
                ht, pool = build(a, site, seed), build(b, site, seed)
                left = {renamed(k): v for k, v in ht.named_parameters()}
                right = dict(pool.named_parameters())
                assert set(left) == set(right) and all(torch.equal(left[k], right[k]) for k in left)
                assert parameters(ht) == parameters(pool)
            print(site, a, b, 'same initial weights at', len(SEEDS), 'seeds, parameters', parameters(ht), flush=True)


def inputs(site):
    d, arr = run.load(site)
    f = pd.read_csv(ROOT / 'preds/rfmplus' / site / 'features.csv', float_precision='round_trip')
    assert f[KEYS].equals(d[KEYS]) and not d.duplicated(KEYS).any()
    x = f[FEATURES].to_numpy(float)
    assert x.shape == (len(d), 12) and np.isfinite(x).all()
    return d, arr, x


def fit(name, d, arr, x, seed, params):
    return predict(CELLS[name][0], d, arr, x, 3, seed, params)


def part(site, name, seed):
    return OUT / site / '_parts' / f'{name}_{seed}.npy'


def saved(site, name, seed):
    folder, label = SAVED[name]
    return ROOT / 'preds' / folder / site / '_parts' / f'{label}_{seed}.npy'


def write(path, values):
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp, values)
    tmp.rename(path)


def check_refit(site):
    path = OUT / site / 'refit_HT+_own_17.npy'            # never inside _parts
    path.parent.mkdir(parents=True, exist_ok=True)
    d, arr, x = inputs(site)
    y = d.y[d.k >= 3].to_numpy()
    if not path.exists():
        start = time.perf_counter()
        write(path, fit('HT+_own', d, arr, x, 17, configs(site)['HT+_own']))
        print(site, 'seconds', round(time.perf_counter() - start, 1))
    new, old = np.load(path), np.load(saved(site, 'HT+_own', 17))
    a, b = np.abs(new - y).mean(), np.abs(old - y).mean()
    gap = abs(a / b - 1)
    row = np.abs(new - old).sum() / old.sum()
    print(site, 'refit MAE gap', round(100 * gap, 4), '%  row difference', round(100 * row, 4), '% of forecast revenue')
    return dict(mae_refit=a, mae_saved=b, gap=gap, row_difference=row, reuse=bool(gap <= TOLERANCE))


def reuse(site):
    """Whether the 15 earlier forecasts of this dataset may be mixed with new ones."""
    return json.loads((OUT / 'check.json').read_text())[site]['reuse']


def train(site):
    (OUT / site / '_parts').mkdir(parents=True, exist_ok=True)
    d, arr, x = inputs(site)
    size = int((d.k >= 3).sum())
    fits, copy = 0, reuse(site)
    for name in CELLS:
        params = configs(site)[name]
        for seed in SEEDS:
            path = part(site, name, seed)
            if path.exists():
                continue
            if copy and name in SAVED and seed in run.SEEDS:
                shutil.copyfile(saved(site, name, seed), path)
                continue
            start = time.perf_counter()
            values = fit(name, d, arr, x, seed, params)
            assert np.isfinite(values).all() and values.shape == (size,)
            write(path, values)
            fits += 1
            print(site, name, seed, 'seconds', round(time.perf_counter() - start, 2), flush=True)
    print(site, 'new fits', fits, flush=True)
    return fits


def single(d, p):
    """MAE, Ratio and mean per-origin Gini of one forecast vector."""
    y = d.y.to_numpy()
    return dict(MAE=np.abs(p - y).mean(), Ratio=p.sum() / y.sum(),
                Gini=np.mean([ev.gini(g.y.to_numpy(), p[g.index]) for _, g in d.groupby('date')]))


def averaged(d, p):
    """Scores of a seed-averaged forecast. ratio_first and ratio_last are the sales ratios at the first and last origin."""
    ix = {k: np.where(d.k == k)[0] for k in sorted(d.k.unique())}
    s = model_scores(d.y.to_numpy(float), p, ix, (d.invoices == 1).to_numpy())
    return dict(MAE=s['mae'], RMSE=s['rmse'], Gini=s['gini'] / 100, Ratio=s['ratio'], MAE_equal=s['mae_equal_sales'],
                period_error=s['period_error'], ratio_first=s['ratio_by_origin'][0], ratio_last=s['ratio_by_origin'][-1],
                top_tenth=s['top_tenth_share'])


def score_frames(site, d, P, params):
    """P maps configuration name to a (rows, 20) matrix. Gini columns are fractions, as in the other CSV files."""
    y, ids, dates = d.y.to_numpy(float), d.id.to_numpy(), d.date.to_numpy()
    metrics, seeds, contrasts = [], [], []
    for name, M in P.items():
        assert M.shape == (len(d), len(SEEDS)) and np.isfinite(M).all()
        each = [dict(site=site, config=name, seed=s, **single(d, M[:, i])) for i, s in enumerate(SEEDS)]
        mae = pd.Series([r['MAE'] for r in each])
        metrics.append(dict(site=site, config=name, **averaged(d, M.mean(1)), seed_sd=mae.std(), seed_min=mae.min(),
                            seed_max=mae.max(), parameters=params[name]))
        seeds += each
    table = pd.DataFrame(seeds).pivot(index='seed', columns='config', values='MAE')
    for key, (a, b) in CONTRASTS.items():
        # Both versions use the same 20 seeds, so each draw takes the same seeds for both. A seed gives them the same
        # initial weights in A, in B and, on UK, in C.
        raw, eq = point(y, P[a], P[b])
        t = two_way(y, ids, P[a], P[b], seeds='paired')
        g = gini_diff(y, ids, dates, P[a], P[b], seeds='paired')
        contrasts.append(dict(site=site, contrast=key, target=a, reference=b, dMAE=raw, low=t['low'], high=t['high'],
                              dMAE_equal=eq, eq_low=t['eq_low'], eq_high=t['eq_high'], dGini=g[0] / 100, glow=g[1] / 100,
                              ghigh=g[2] / 100, seeds_better=int((table[a] < table[b]).sum()), seeds='paired'))
    return dict(metrics=pd.DataFrame(metrics), seeds=pd.DataFrame(seeds), contrasts=pd.DataFrame(contrasts))


def score(site):
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv').query('k >= 3').reset_index(drop=True)
    P = {name: np.stack([np.load(part(site, name, s)) for s in SEEDS], 1) for name in CELLS}
    for name in SAVED if reuse(site) else ():             # the copies must still equal the originals
        for s in run.SEEDS:
            np.testing.assert_array_equal(np.load(saved(site, name, s)), np.load(part(site, name, s)))
    return score_frames(site, d, P, {name: parameters(build(name, site, 17)) for name in CELLS})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('task', choices=['check', 'train', 'score'])
    cli.add_argument('sites', nargs='*')
    args = cli.parse_args()
    if args.task == 'check':
        check_init()
        result = {site: check_refit(site) for site in SITES}
        (OUT / 'check.json').write_text(json.dumps(result, indent=1))
        for site in SITES:
            print(site, 'reuse the 15 earlier forecasts' if result[site]['reuse'] else 'refit all 80, gap above 1%')
    elif args.task == 'train':
        if os.environ.get('CLV_RUN') != '1':
            cli.error('launch training with retry.sh')
        for site in args.sites or SITES:
            train(site)
    else:
        publish('ablation20', score, ['metrics', 'seeds', 'contrasts'])
