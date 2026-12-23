"""Cross five customer splits with five training seeds, without changing audit.py."""
import argparse
import itertools
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import audit
from models import fit_prototype

ROOT = Path(__file__).resolve().parent
PARTS = ROOT / 'logs' / 'audit_restarts'
DEST = ROOT / 'results' / 'audit_restarts.csv'
SEEDS = [42, 7, 13, 101, 2024]
VARIANTS = ('A0', 'A1', 'A2', 'A3')
JOBS = [(split, variant, seed) for seed, split, variant in
        itertools.product(SEEDS, audit.HT_SPLITS, VARIANTS)]
COLUMNS = ['split', 'variant', 'seed', 'MAE', 'RMSE', 'R2', 'pred_mean', 'pred_sd',
           'cv', 'spearman', 'collapsed']


def checkpoint(job):
    split, variant, seed = job
    return PARTS / f'{split}_{variant}_{seed}.csv'


def workers(shard):
    if os.environ.get('CLV_RUN') != '1':
        raise SystemExit('Use retry.sh for fitting')
    if DEST.exists():
        raise FileExistsError(DEST)
    PARTS.mkdir(parents=True, exist_ok=True)
    clv = pd.read_csv(audit.SRC / 'data/processed/clv_dataset.csv')
    ids = clv['Customer ID'].values
    y = clv.CLV.to_numpy(float)
    full, pre, _ = audit.sequences()
    x = {'A0': np.array([audit.pad(full[c]) for c in ids], float),
         'A1': np.array([audit.pad(pre[c]) for c in ids], float),
         'A2': np.array([audit.pad(pre[c], first=False) for c in ids], float)}
    base = pd.read_csv(ROOT / 'results' / 'audit.csv').set_index(['split', 'model'])
    jobs = JOBS if shard == 'all' else JOBS[int(shard)::2]
    for i, job in enumerate(jobs, 1):
        path = checkpoint(job)
        if path.exists():
            continue
        start = time.perf_counter()
        split, variant, seed = job
        tr, te = audit.train_test_split(np.arange(len(y)), test_size=0.2, random_state=split)
        if variant == 'A3':
            mask = np.zeros(len(y), bool)
            mask[tr] = True
            z = audit.scale(x['A2'], mask)
        else:
            z = audit.scale(x[variant])
        print('start', i, job, flush=True)
        p = fit_prototype(seed, z[tr], y[tr], z[te])
        assert np.isfinite(p).all()
        stats = audit.scores(y[te], p)
        mean, sd = float(p.mean()), float(p.std())
        cv = sd / mean if mean != 0 else 0.0 if sd == 0 else np.inf
        stats.update(split=split, variant=variant, seed=seed, pred_mean=mean, pred_sd=sd,
                     cv=cv, spearman=spearmanr(y[te], p).statistic, collapsed=cv < 0.01)
        tmp = path.with_suffix('.tmp')
        pd.DataFrame([stats], columns=COLUMNS).to_csv(tmp, index=False)
        tmp.rename(path)
        delta = stats['MAE'] - base.loc[(split, variant), 'MAE'] if seed == 42 else None
        print('done', i, job, 'MAE', stats['MAE'], 'cv', cv, 'delta42', delta,
              'seconds', round(time.perf_counter() - start, 1), flush=True)


def summarize(df):
    assert len(df) == len(JOBS) and set(map(tuple, df[COLUMNS[:3]].values)) == set(JOBS)
    assert df.collapsed.equals(df.cv < 0.01)
    base = pd.read_csv(ROOT / 'results' / 'audit.csv')
    old = base[base.model.isin(VARIANTS)].rename(columns={'model': 'variant'})
    check = df[df.seed == 42].merge(old, on=['split', 'variant'], validate='one_to_one')
    assert len(check) == 20
    err = (check.MAE_x - check.MAE_y).abs()
    print('seed 42 max absolute MAE error', err.max(), 'above 1e-6', (err > 1e-6).sum())
    print(df.groupby('variant').collapsed.agg(['sum', 'size', 'mean']).to_string())
    good = df[~df.collapsed].pivot(index=['split', 'seed'], columns='variant', values='MAE')
    for variant in ('A1', 'A2'):
        pair = good.reindex(columns=['A0', variant]).dropna()
        diff = pair[variant] - pair.A0
        print(variant, 'minus A0, retained', len(diff), 'positive', (diff > 0).sum())
        if diff.empty:
            print('No usable pairs')
            continue
        p = wilcoxon(diff, alternative='two-sided').pvalue if (diff != 0).any() else 1.0
        print('mean MAE difference', diff.mean(), 'exploratory Wilcoxon p', p)
        by_split = diff.groupby(level=0).agg(['sum', 'size'])
        print(by_split.to_string())
        if len(by_split) > 1:
            idx = np.random.default_rng(2026).integers(len(by_split), size=(5000, len(by_split)))
            boot = by_split['sum'].values[idx].sum(1) / by_split['size'].values[idx].sum(1)
            print('split bootstrap 95% interval', np.percentile(boot, [2.5, 97.5]))


def combine():
    if DEST.exists():
        return summarize(pd.read_csv(DEST))
    rows = [pd.read_csv(checkpoint(job), float_precision='round_trip') for job in JOBS]
    df = pd.concat(rows, ignore_index=True)
    summarize(df)
    tmp = DEST.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    tmp.rename(DEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['0', '1', 'all', 'combine'])
    args = parser.parse_args()
    if args.task == 'combine':
        combine()
    else:
        workers(args.task)
        if args.task == 'all':
            combine()
