"""HT+ with longer invoice inputs: UK 16 invoices x 64 lines, CJ 48 invoices x 32 lines.

build  cohorts/<site>_long.npz from the ledger, checked against cohorts/<site>.{csv,npz} (never rewritten).
train  five refits with the settings selected for HT+ (launch with retry.sh).
score  results/longhist_{metrics,seeds,contrasts}.csv from saved forecasts (CPU).
"""
import argparse
import os
import sys
import time

if 'score' in sys.argv[1:2]:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'          # an empty value does not hide the GPU on Windows

import numpy as np
import pandas as pd

import data
from ablation20 import averaged, inputs, parameters, single, write
from extra_checks import gini_diff, point, two_way
from models import SeqNet
from noattn import fixed_config
from robustness import FEATURES, KEYS, ROOT, SITES, predict, publish, run, torch

OUT = ROOT / 'preds' / 'longhist'
NAME = 'HT+_long'
LIMITS = {'UK': (16, 64), 'CJ': (48, 32)}
REFERENCES = ('HT+', 'RFM-NN+')
FREE_GB = 4


def build(site):
    path = ROOT / 'cohorts' / f'{site}_long.npz'
    n_inv, n_line = LIMITS[site]
    if not path.exists():
        a, s = data.read(site), data.SETTINGS[site]
        frames, arrays = [], []
        for k in data.ORIGINS:
            t = pd.Timestamp(s['start']) + pd.Timedelta(days=int(s['h'] * k))
            z, arr = data.cohort(a, t, s['h'], n_inv, n_line)
            frames.append(z.assign(date=str(t.date())))
            arrays.append({key: arr[key] for key in ('inv', 'prod', 'num')})
        d = pd.concat(frames, ignore_index=True)
        raw = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
        assert (d.id.values == raw.id.values).all() and (d.date.values == raw.date.values).all()
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **{key: np.concatenate([x[key] for x in arrays]) for key in arrays[0]})
        tmp.rename(path)
    with np.load(path) as z, np.load(ROOT / 'cohorts' / f'{site}.npz') as old:
        arr = {key: z[key] for key in z}
        s, l = old['prod'].shape[1:]
        assert arr['prod'].shape[1:] == (n_inv, n_line)
        assert np.array_equal(arr['inv'][:, -s:], old['inv'])
        assert np.array_equal(arr['prod'][:, -s:, :l], old['prod']) and np.array_equal(arr['num'][:, -s:, :l], old['num'])
    print(site, 'long tensors verified', arr['prod'].shape, flush=True)
    return arr


def read_shares(site, d, arr):
    """Percentage of the invoice lines in the test histories that the network reads, and of test histories that stay truncated."""
    f = pd.read_csv(ROOT / 'preds/rfmplus' / site / 'features.csv', float_precision='round_trip')
    test = (d.k >= 3).to_numpy()
    lines = np.rint(f.lines_per_inv.to_numpy() * d.invoices.to_numpy())
    kept = (arr['prod'][test] > 0).sum((1, 2))
    assert (kept <= lines[test]).all()
    return 100 * kept.sum() / lines[test].sum(), 100 * (kept < lines[test]).mean()


def train(site):
    parts = OUT / site / '_parts'
    parts.mkdir(parents=True, exist_ok=True)
    d, _, x = inputs(site)
    arr = build(site)
    params = dict(fixed_config(site), n_inv=LIMITS[site][0], chunk=256)    # smaller forecast chunks, same training batch
    if run.DEV == 'cuda':
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        if free < FREE_GB:
            raise SystemExit(f'only {free:.1f} GB free')
    for seed in run.SEEDS:
        path = parts / f'{NAME}_{seed}.npy'
        if path.exists():
            continue
        start = time.perf_counter()
        values = predict('HT', d, arr, x, 3, seed, params)
        assert np.isfinite(values).all() and values.shape == (int((d.k >= 3).sum()),)
        write(path, values)
        print(site, NAME, seed, 'seconds', round(time.perf_counter() - start, 1), flush=True)


def score_frames(site, d, P, shares, count):
    y, ids, dates = d.y.to_numpy(float), d.id.to_numpy(), d.date.to_numpy()
    M = P[NAME]
    seeds = pd.DataFrame([dict(site=site, config=NAME, seed=s, **single(d, M[:, i])) for i, s in enumerate(run.SEEDS)])
    metrics = pd.DataFrame([dict(site=site, config=NAME, **averaged(d, M.mean(1)), seed_sd=seeds.MAE.std(),
                                 lines_read=shares[0], histories_cut=shares[1], parameters=count)])
    rows = []
    for ref in REFERENCES:
        raw, eq = point(y, M, P[ref])
        t = two_way(y, ids, M, P[ref], seeds='independent')
        g = gini_diff(y, ids, dates, M, P[ref], seeds='independent')
        f = two_way(y, ids, M, P[ref])                  # averaged forecasts held fixed, as in Table 6
        rows.append(dict(site=site, target=NAME, reference=ref, dMAE=raw, low=t['low'], high=t['high'],
                         dMAE_equal=eq, eq_low=t['eq_low'], eq_high=t['eq_high'], dGini=g[0] / 100, glow=g[1] / 100,
                         ghigh=g[2] / 100, seeds='independent', fixed_low=f['low'], fixed_high=f['high']))
    return dict(metrics=metrics, seeds=seeds, contrasts=pd.DataFrame(rows))


def score(site):
    raw = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    d = raw[raw.k >= 3].reset_index(drop=True)
    P = {NAME: np.stack([np.load(OUT / site / '_parts' / f'{NAME}_{s}.npy') for s in run.SEEDS], 1)}
    for ref in REFERENCES:
        P[ref] = np.stack([np.load(ROOT / 'preds/rfmplus' / site / '_parts' / f'{ref}_{s}.npy') for s in run.SEEDS], 1)
    cfg = fixed_config(site)
    net = SeqNet('HT', 0., cfg['width'], cfg['layers'], cfg['heads'], cfg['dropout'], len(FEATURES), LIMITS[site][0])
    return score_frames(site, d, P, read_shares(site, raw, build(site)), parameters(net))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('task', choices=['build', 'train', 'score'])
    cli.add_argument('sites', nargs='*')
    args = cli.parse_args()
    if args.task == 'score':
        publish('longhist', score, ['metrics', 'seeds', 'contrasts'])
    else:
        if args.task == 'train' and os.environ.get('CLV_RUN') != '1':
            cli.error('launch training with retry.sh')
        for site in args.sites or SITES:
            (build if args.task == 'build' else train)(site)
