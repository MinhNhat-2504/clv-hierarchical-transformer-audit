"""Reproduce the post hoc manuscript checks from frozen cohorts and forecasts.

Run python -B review_checks.py after the primary, expanded, enriched and full-history
benchmarks. Creates results/review_checks.json once, then verifies it on later runs.
Ratios and paired Gini differences are fractions (multiply by 100 for the paper).
"""
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
import pandas as pd

import evaluate as ev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
KEYS = ['id', 'date']
FAMILIES = {'tests': 9, 'rfmplus_tests': 5, 'sensitivity_tests': 3, 'bgfull_tests': 2}
PAIR = ('HT+', 'RFM-NN+')
NONOVERLAP = (3, 4, 5)
DRAWS = 500_000


def sign_flip(diff: np.ndarray, seed: int, draws: int = DRAWS) -> np.ndarray:
    """Two-sided raw p-values for columns of customer-level error differences."""
    diff = np.asarray(diff, dtype=np.float64)
    if diff.ndim != 2 or not diff.size or not np.isfinite(diff).all() or draws < 1:
        raise ValueError('Expected a finite customers-by-comparisons matrix and positive draw count')
    rng = np.random.default_rng(seed)
    observed = np.abs(diff.sum(axis=0))
    hits = np.zeros(diff.shape[1], dtype=np.int64)
    for start in range(0, draws, 1000):
        shape = (min(draws - start, 1000), len(diff))
        signs = 2 * rng.integers(0, 2, size=shape, dtype=np.int8) - 1
        hits += (np.abs(signs.astype(float) @ diff) >= observed).sum(axis=0)
    return (hits + 1) / (draws + 1)


def sensitivity(site, d, seed):
    """Recheck the four original Holm families separately within each retailer."""
    frames = []
    for family, n in FAMILIES.items():
        t = pd.read_csv(RESULTS / f'{family}.csv')
        t = t.loc[t.site == site, ['target', 'reference', 'p_holm', 'dMAE']]
        assert len(t) == n and not t.duplicated(['target', 'reference']).any()
        frames.append(t.assign(family=family))
    tests = pd.concat(frames, ignore_index=True)
    models = sorted(set(tests.target) | set(tests.reference))
    errors = d[models].sub(d.y, axis=0).abs().groupby(d.id).sum()
    diff = np.column_stack([errors[a] - errors[b] for a, b in zip(tests.target, tests.reference)])
    np.testing.assert_allclose(diff.sum(0) / len(d), tests.dMAE, atol=1e-8)
    tests['draws'] = DRAWS
    tests['p_large'] = sign_flip(diff, seed)
    tests['hits'] = np.rint(tests.p_large * (DRAWS + 1) - 1).astype(int)
    tests['holm_large'] = tests.groupby('family').p_large.transform(lambda p: ev.holm(p.to_numpy()))
    return tests.to_dict('records')


def coverage(site, d):
    """Count each line once per test history in which it occurs, including overlaps."""
    raw = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    f = pd.read_csv(ROOT / 'preds' / 'rfmplus' / site / 'features.csv')
    mask = raw.k >= 3
    assert f[KEYS].equals(raw[KEYS]) and raw.loc[mask, KEYS].reset_index(drop=True).equals(d[KEYS])
    lines = np.rint(f.loc[mask, 'lines_per_inv'].to_numpy() * d.invoices.to_numpy()).astype(int)
    with np.load(ROOT / 'cohorts' / f'{site}.npz') as seq:
        inv, prod = seq['inv'][mask], seq['prod'][mask]
    assert prod.shape == (len(d), 16, 8)
    np.testing.assert_array_equal((inv[..., 0] > 0).sum(1), d.invoices.clip(upper=16))
    counts = np.rint(np.expm1(4 * inv[..., 1])).astype(int)
    np.testing.assert_array_equal((prod > 0).sum(2), counts.clip(max=8))
    assert (counts.sum(1) <= lines).all()
    kept = int((prod > 0).sum())
    return dict(n=len(d), customers=d.id.nunique(), origins=d.date.nunique(),
                invoices_over_16=(d.invoices > 16).mean(), total_lines=int(lines.sum()),
                kept_lines=kept, kept_line_fraction=kept / lines.sum())


def check_site(site, seed):
    d, preds = ev.load(site)
    assert set(preds) == set(ev.MODELS) and not d.duplicated(KEYS).any()
    extra = {'BG/NBD-full': ('bgfull', 'BG_NBD-full'), 'HT-ext': ('expanded', 'HT')}
    extra.update({m: ('rfmplus', m) for m in [*PAIR, 'LightGBM+', 'XGBoost+', 'RF+']})
    for name, (folder, filename) in extra.items():
        p = pd.read_csv(ROOT / 'preds' / folder / site / f'{filename}.csv')
        assert p[KEYS].equals(d[KEYS]) and np.isfinite(p['mean']).all()
        if name in PAIR:
            np.testing.assert_allclose(p[ev.SEEDS].mean(axis=1), p['mean'], rtol=1e-10)
        d[name] = p['mean']

    paired = ev.tests(site, d, target=PAIR[0], references=[PAIR[1]])
    paired = paired.drop(columns=['p', 'p_holm']).to_dict('records')[0]
    d['delta'] = (d[PAIR[0]] - d.y).abs() - (d[PAIR[1]] - d.y).abs()
    models = ['HT', 'LSTM', *PAIR]
    origins = {}
    for date, g in d.groupby('date'):
        origins[date] = dict(k=g.k.iloc[0], n=len(g), delta=g.delta.mean(),
                             ratio={m: g[m].sum() / g.y.sum() for m in models})
    assert {o['k'] for o in origins.values()} == {3, 3.5, 4, 4.5, 5}
    nonoverlap = [o['k'] in NONOVERLAP for o in origins.values()]
    metrics = {}
    for m in models:
        error = d[m] - d.y
        ratios = np.array([o['ratio'][m] for o in origins.values()])
        metrics[m] = dict(mae=error.abs().mean(), rmse=(error ** 2).mean() ** .5,
                          pooled_ratio=d[m].sum() / d.y.sum(), mean_absolute_ratio_error=abs(1 - ratios).mean(),
                          mean_absolute_ratio_error_nonoverlap=abs(1 - ratios[nonoverlap]).mean())
    return dict(coverage=coverage(site, d), origins=origins, models=metrics, paired=paired,
                n_origins_lower_mae=int(sum(o['delta'] < 0 for o in origins.values())),
                delta_nonoverlap=d.loc[d.k.isin(NONOVERLAP), 'delta'].mean(),
                inference_check=sensitivity(site, d, seed))


if __name__ == '__main__':
    # ev.tests consumes the default RNG seeded at 2026 in UK, CJ order.
    checks = {site: check_site(site, 20261223 + i) for i, site in enumerate(('UK', 'CJ'))}
    output = RESULTS / 'review_checks.json'
    data = json.dumps(checks, allow_nan=False, indent=2)
    if output.exists():
        if json.loads(output.read_text(encoding='utf-8')) != checks:
            raise ValueError(f'Checks differ from {output}, existing results left unchanged')
        print('Verified', output)
    else:
        with output.open('x', encoding='utf-8') as stream:
            stream.write(data + '\n')
        print('Created', output)
