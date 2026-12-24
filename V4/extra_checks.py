"""Numbers for Tables 4 and 6 and for the text that need only saved forecasts (CPU, no training).

Writes results/extra_checks.json and results/selected_settings.json once and never overwrites them. The second file
lists the settings that each 20-trial search selected. The first holds for each dataset:
  models              scores of 19 forecasts
  contrasts           MAE and Gini differences over the five test origins
  views               the same MAE differences on fewer origins or with training seeds resampled
  corrected           HT+ after dividing by its own sales ratio in the last closed window
  rmse                RMSE differences
  coverage, outcome, origin_differences

Units: gini, period_error and all shares are percentages, dgini is in points (x100), MAE and RMSE are in the
currency of the dataset. Every difference is a minus b, with a 95% percentile interval. Customers are resampled
together with all their origins. seeds='independent' also resamples the training seeds of the two models
separately. An interval that an earlier file already holds is copied, not recomputed.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

if __name__ == '__main__':                             # the worker processes inherit this
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np
import pandas as pd

import data

ROOT = Path(__file__).resolve().parent
KEYS = ['id', 'date']
SEEDS = ['17', '42', '91', '123', '2026']
TEST = (3, 3.5, 4, 4.5, 5)
LATE = (4, 4.5, 5)                                     # origins whose previous window has closed
ORIGINS = {'all': TEST, 'nonoverlap': (3, 4, 5), 'first_two': (3, 3.5), 'last_three': LATE}
PRIMARY = ['History', 'BG/NBD+GG', 'RF', 'LightGBM', 'XGBoost', 'RFM-NN', 'LSTM', 'HT-orig', 'HT-seq', 'HT']
PLUS = ['RF+', 'LightGBM+', 'XGBoost+', 'RFM-NN+', 'HT+']
PAIRS = ([('HT', m) for m in PRIMARY[:-1] + ['RFM-NN+', 'BG/NBD-full']]
         + [(m, m[:-1]) for m in PLUS]
         + [('RFM-NN', m) for m in ('RF', 'LightGBM', 'XGBoost')]
         + [('HT+', 'RFM-NN+'), ('RFM-NN+', 'History'), ('HT+', 'History'), ('BG/NBD-full', 'HT+'),
            ('BG/NBD-full', 'RFM-NN+'), ('BG/NBD-full', 'BG/NBD+GG')])
VIEWS = ([('HT', m, 'all', 'independent') for m in PRIMARY[:7]]
         + [('HT-ext', 'HT', 'all', 'independent')]
         + [('RFM-NN', m, 'all', 'independent') for m in ('RF', 'LightGBM', 'XGBoost')]
         + [(a, b, 'all', 'independent') for a, b in (('RFM-NN+', 'RFM-NN'), ('HT+', 'HT'), ('HT+', 'RFM-NN+'),
                                                      ('RFM-NN+', 'History'), ('HT+', 'History'))]
         + [('HT', 'RF', 'nonoverlap', 'fixed'), ('HT+', 'RFM-NN+', 'nonoverlap', 'fixed'),
            ('HT+', 'RFM-NN+', 'nonoverlap', 'independent')]
         + [(a, b, o, 'fixed') for a, b in (('RFM-NN+', 'RFM-NN'), ('HT+', 'HT'), ('RFM-NN+', 'History'))
            for o in ('first_two', 'last_three')])
ORIGIN_PAIRS = [('RFM-NN+', 'RFM-NN'), ('HT+', 'HT'), ('HT+', 'RFM-NN+'), ('RFM-NN+', 'HT'), ('RFM-NN+', 'History')]


# ---------------------------------------------------------------- statistics
def equal_sales(y, p, w=None):
    """Multiply p by one constant so that its total equals realized sales."""
    w = 1.0 if w is None else w
    return p * ((w * y).sum() / (w * p).sum())


def point(y, a, b):
    """MAE(a) - MAE(b) of seed-averaged forecasts, raw and at equal sales. a and b are (rows, seeds)."""
    a, b = a.mean(1), b.mean(1)
    raw = np.abs(a - y).mean() - np.abs(b - y).mean()
    return raw, np.abs(equal_sales(y, a) - y).mean() - np.abs(equal_sales(y, b) - y).mean()


def draw_seeds(rng, a, b, seeds):
    """Average the seed columns with fixed, paired or independent bootstrap weights."""
    if seeds == 'fixed':
        return a.mean(1), b.mean(1)
    va = rng.multinomial(a.shape[1], np.full(a.shape[1], 1 / a.shape[1])) / a.shape[1]
    if seeds == 'paired':
        assert a.shape == b.shape
        return a @ va, b @ va
    assert seeds == 'independent'
    return a @ va, b @ (rng.multinomial(b.shape[1], np.full(b.shape[1], 1 / b.shape[1])) / b.shape[1])


def resample(ids, draws, seed):
    """Yield the generator and bootstrap customer weights expanded to rows."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(ids, return_inverse=True)
    n = len(codes)
    for _ in range(draws):
        yield rng, rng.multinomial(n, np.full(n, 1 / n))[inv]


def ends(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def two_way(y, ids, a, b, seeds='fixed', draws=5000, seed=20261224):
    """Intervals of the raw and equal-sales MAE differences. The constant is recomputed in every draw."""
    out = np.empty((draws, 2))
    for i, (rng, w) in enumerate(resample(ids, draws, seed)):
        pa, pb = draw_seeds(rng, a, b, seeds)
        out[i, 0] = (w * (np.abs(pa - y) - np.abs(pb - y))).sum()
        out[i, 1] = (w * (np.abs(equal_sales(y, pa, w) - y) - np.abs(equal_sales(y, pb, w) - y))).sum()
        out[i] /= w.sum()
    lo, hi = ends(out)
    return dict(low=lo[0], high=hi[0], eq_low=lo[1], eq_high=hi[1])


def weighted_gini(y, s, w):
    """evaluate.gini's inner function when row i is repeated w[i] times, without building the rows."""
    o = np.argsort(-s, kind='stable')
    y, m = y[o], w[o].astype(float)
    n, total = m.sum(), (m * y).sum()
    before_y = np.cumsum(m * y) - m * y
    before_n = np.cumsum(m) - m
    tri = m * (m + 1) / 2
    return ((m * before_y + tri * y).sum() / total - (m * before_n + tri).sum() / n) / n


def gini_diff(y, ids, dates, a, b, seeds='fixed', draws=1000, seed=20261225):
    """Difference in normalized Gini in points, averaged over dates, with its interval."""
    rows = [np.where(dates == t)[0] for t in sorted(set(dates))]

    def diff(pa, pb, w):
        return 100 * np.mean([(weighted_gini(y[ix], pa[ix], w[ix]) - weighted_gini(y[ix], pb[ix], w[ix]))
                              / weighted_gini(y[ix], y[ix], w[ix]) for ix in rows])

    out = [diff(*draw_seeds(rng, a, b, seeds), w) for rng, w in resample(ids, draws, seed)]
    return diff(a.mean(1), b.mean(1), np.ones(len(y), int)), *ends(out)


def correct(y, p, ix, w=None):
    """At origin k, divide p by its own sales ratio at origin k - 1, whose window closes on that day."""
    w = np.ones(len(y)) if w is None else w
    out = p.copy()
    for k in LATE:
        prev = ix[k - 1]
        out[ix[k]] = p[ix[k]] * (w[prev] * y[prev]).sum() / (w[prev] * p[prev]).sum()
    return out


def corrected_diff(y, ids, a, b, ix, correct_b, seeds, draws=5000, seed=20261226):
    """MAE(a corrected) - MAE(b) on the last three origins. The correction is recomputed in every draw."""
    late = np.concatenate([ix[k] for k in LATE])

    def diff(pa, pb, w):
        pa, pb = correct(y, pa, ix, w), correct(y, pb, ix, w) if correct_b else pb
        return (w * (np.abs(pa - y) - np.abs(pb - y)))[late].sum() / w[late].sum()

    out = [diff(*draw_seeds(rng, a, b, seeds), w) for rng, w in resample(ids, draws, seed)]
    return diff(a.mean(1), b.mean(1), np.ones(len(y))), *ends(out)


def rmse_diff(y, ids, a, b, draws=5000, seed=20261227):
    ea, eb = (a.mean(1) - y) ** 2, (b.mean(1) - y) ** 2

    def diff(w):
        return ((w * ea).sum() / w.sum()) ** .5 - ((w * eb).sum() / w.sum()) ** .5

    return diff(np.ones(len(y))), *ends([diff(w) for _, w in resample(ids, draws, seed)])


# ---------------------------------------------------------------- scores of one forecast
def norm_gini(y, p):
    one = np.ones(len(y), int)
    return 100 * weighted_gini(y, p, one) / weighted_gini(y, y, one)


def model_scores(y, p, ix, single):
    ratio = [p[i].sum() / y[i].sum() for i in ix.values()]
    top = [i[np.argsort(-p[i], kind='stable')[:int(np.ceil(len(i) / 10))]] for i in ix.values()]
    late = np.concatenate([ix[k] for k in LATE])
    square = np.sort((p - y) ** 2)[::-1]
    return dict(mae=np.abs(p - y).mean(), rmse=((p - y) ** 2).mean() ** .5, ratio=p.sum() / y.sum(),
                mae_equal_sales=np.abs(equal_sales(y, p) - y).mean(),
                period_error=100 * np.mean(np.abs(np.array(ratio) - 1)), ratio_by_origin=ratio,
                gini=np.mean([norm_gini(y[i], p[i]) for i in ix.values()]),
                top_tenth_share=100 * np.mean([y[t].sum() / y[i].sum() for t, i in zip(top, ix.values())]),
                top_tenth_single=100 * np.mean([single[t].mean() for t in top]),
                top1_squared_error=100 * square[:int(np.ceil(len(y) / 100))].sum() / square.sum(),
                late_mae=np.abs(p - y)[late].mean(), late_mae_corrected=np.abs(correct(y, p, ix) - y)[late].mean())


def forecasts(site, d):
    """Two views of each saved forecast, both as (rows, columns): the saved mean and the single seeds.

    A model without seeds has one column in both. Scores always use the saved mean, because averaging the
    rounded seed columns again can reorder customers with nearly equal forecasts.
    """
    files = {m: f'{site}/{m.replace("/", "_")}' for m in PRIMARY}
    files['HT-ext'] = f'expanded/{site}/HT'
    files.update({m: f'rfmplus/{site}/{m}' for m in PLUS})
    files['BG/NBD-full'] = f'bgfull/{site}/BG_NBD-full'
    files.update({m: f'noattn/{site}/{m}' for m in ('HT-pool', 'HT-pool-tuned')})
    mean, single = {}, {}
    for m, f in files.items():
        p = pd.read_csv(ROOT / 'preds' / f'{f}.csv')
        assert p[KEYS].equals(d[KEYS]), m
        mean[m] = p[['mean']].to_numpy(float)
        single[m] = p[SEEDS].to_numpy(float) if set(SEEDS) <= set(p) else mean[m]
        assert np.isfinite(single[m]).all(), m
        np.testing.assert_allclose(single[m].mean(1), mean[m][:, 0], rtol=1e-5, atol=1e-3)
    assert len(mean) == 19
    return mean, single


# ---------------------------------------------------------------- intervals that earlier files already hold
def published(site):
    """{(a, b): (difference, low, high, source)} for MAE and Gini, also stored in the reverse direction."""
    mae, gini = {}, {}

    def put(target, a, b, x, lo, hi, source, scale=1):
        for key, val in {(a, b): (x, lo, hi), (b, a): (-x, -hi, -lo)}.items():
            target.setdefault(key, (*(scale * v for v in val), source))

    for name in ('tests', 'rfmplus_tests', 'bgfull_tests'):
        t = pd.read_csv(ROOT / 'results' / f'{name}.csv', float_precision='round_trip')
        for r in t[t.site == site].itertuples():
            put(mae, r.target, r.reference, r.dMAE, r.low, r.high, f'{name}.csv')
            put(gini, r.target, r.reference, r.dGini, r.glow, r.ghigh, f'{name}.csv', 100)
        if name == 'rfmplus_tests':
            for r in t[t.site == site].itertuples():     # enriched minus base, MAE only. HT+ - HT is already there
                put(mae, r.reference, r.base, r.dMAE_vs_base, r.base_low, r.base_high, f'{name}.csv, base columns')
    r = json.loads((ROOT / 'results' / 'review_checks.json').read_text(encoding='utf-8'))[site]['paired']
    put(mae, r['target'], r['reference'], r['dMAE'], r['low'], r['high'], 'review_checks.json')
    put(gini, r['target'], r['reference'], r['dGini'], r['glow'], r['ghigh'], 'review_checks.json', 100)
    return mae, gini


def contrast(site, a, b):
    D, (mae, gini) = load(site), published(site)
    y, ids, A, B = D.y, D.ids, D.mean[a], D.mean[b]
    raw, eq = point(y, A, B)
    t = two_way(y, ids, A, B)
    row = dict(a=a, b=b, dmae=raw, low=t['low'], high=t['high'], mae_source='extra_checks',
               dmae_equal=eq, eq_low=t['eq_low'], eq_high=t['eq_high'])
    if (a, b) in mae:
        x, lo, hi, src = mae[a, b]
        np.testing.assert_allclose(x, raw, atol=1e-6)
        row.update(low=lo, high=hi, mae_source=src)
    g, lo, hi = gini_diff(y, ids, D.dates, A, B, draws=1 if (a, b) in gini else 1000)
    src = 'extra_checks'
    if (a, b) in gini:
        x, lo, hi, src = gini[a, b]
        np.testing.assert_allclose(x, g, atol=1e-6)
    return dict(row, dgini=g, g_low=lo, g_high=hi, gini_source=src)


def view(site, a, b, origins, seeds):
    D = load(site)
    m = np.isin(D.k, ORIGINS[origins])
    raw, eq = point(D.y[m], D.mean[a][m], D.mean[b][m])
    Q = D.mean if seeds == 'fixed' else D.single
    return dict(a=a, b=b, origins=origins, seeds=seeds, dmae=raw, dmae_equal=eq,
                **two_way(D.y[m], D.ids[m], Q[a][m], Q[b][m], seeds=seeds))


def corrected(site, b, correct_b, seeds):
    D = load(site)
    Q = D.mean if seeds == 'fixed' else D.single
    x, lo, hi = corrected_diff(D.y, D.ids, Q['HT+'], Q[b], D.ix, correct_b, seeds)
    return dict(a='HT+ corrected', b=b + (' corrected' if correct_b else ''), seeds=seeds, dmae=x, low=lo, high=hi)


def rmse(site, a, b):
    D = load(site)
    x, lo, hi = rmse_diff(D.y, D.ids, D.mean[a], D.mean[b])
    return dict(a=a, b=b, drmse=x, low=lo, high=hi)


# ---------------------------------------------------------------- inputs read by the networks
def coverage(site, raw):
    mask = (raw.k >= 3).to_numpy()
    d = raw[mask]
    f = pd.read_csv(ROOT / 'preds' / 'rfmplus' / site / 'features.csv', float_precision='round_trip')
    assert f[KEYS].equals(raw[KEYS])
    lines = np.rint(f.lines_per_inv.to_numpy()[mask] * d.invoices.to_numpy())
    with np.load(ROOT / 'cohorts' / f'{site}.npz') as z:
        inv, prod, num = z['inv'][mask], z['prod'][mask], z['num'][mask]
    kept = prod > 0
    count = np.rint(np.expm1(4 * inv[..., 1].astype(float)))              # true number of lines of each kept invoice
    spend = np.expm1(4 * num[..., 1].astype(float))[kept].sum()
    cut = (d.invoices.to_numpy() > prod.shape[1]) | (count > prod.shape[2]).any(1)
    tenure = f.tenure.to_numpy()
    limit = tenure[~mask].max()
    return dict(rows=int(mask.sum()), lines_read=100 * kept.sum() / lines.sum(), spending_read=100 * spend / d.total.sum(),
                histories_cut=100 * cut.mean(), tenure_refit_max=limit, tenure_test_max=tenure[mask].max(),
                tenure_above=100 * (tenure[mask] > limit).mean(), single_invoice=100 * (d.invoices == 1).mean(),
                other_sales=other_sales(site, d))


def other_sales(site, d):
    """Share of the sales to identified customers in the test outcome windows that came from customers outside the cohorts."""
    a, h = data.read(site), pd.Timedelta(days=data.SETTINGS[site]['h'])
    total = 0.
    for date, cohort in d.groupby('date'):
        t = pd.Timestamp(date)
        window = a[(a.day >= t) & (a.day < t + h)]
        np.testing.assert_allclose(window.v[window.id.isin(cohort.id)].sum(), cohort.y.sum())
        total += window.v.sum()
    return 100 * (1 - d.y.sum() / total)


def selected_settings(site):
    """Settings with the lowest validation MAE in each search. HT-orig and BG/NBD+GG were not tuned."""
    out = {}
    for folder, names in {'': PRIMARY, 'expanded': ['HT'], 'rfmplus': PLUS, 'noattn': ['HT-pool-tuned']}.items():
        for m in names:
            path = ROOT / 'preds' / folder / site / f'{m.replace("/", "_")}_trials.csv'
            if not path.exists():
                assert m in ('History', 'BG/NBD+GG', 'HT-orig'), path
                continue
            t = pd.read_csv(path, float_precision='round_trip')
            best = t.loc[t.value.idxmin()]
            name = {'expanded': 'HT-ext', 'noattn': 'Retuned control'}.get(folder, m)
            out[name] = dict(validation_mae=best.value, **{c[7:]: best[c] for c in t if c.startswith('params_')})
    return out


@lru_cache(None)
def load(site):
    """Outcomes and saved forecasts of the five test origins, read once per process."""
    raw = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
    d = raw[raw.k >= 3].reset_index(drop=True)
    assert not d.duplicated(KEYS).any()
    k = d.k.to_numpy(float)
    ix = {t: np.where(k == t)[0] for t in sorted(d.k.unique())}
    assert tuple(ix) == TEST
    mean, single = forecasts(site, d)
    return SimpleNamespace(raw=raw, y=d.y.to_numpy(float), ids=d.id.to_numpy(), dates=d.date.to_numpy(), k=k, ix=ix,
                           one_invoice=(d.invoices == 1).to_numpy(), mean=mean, single=single)


def descriptive(site):
    """Everything without a bootstrap."""
    D = load(site)
    return dict(models={m: model_scores(D.y, p[:, 0], D.ix, D.one_invoice) for m, p in D.mean.items()},
                coverage=coverage(site, D.raw),
                outcome=dict(mean=D.y.mean(), sd=D.y.std(ddof=1), median=np.median(D.y),
                             mean_by_origin=[D.y[i].mean() for i in D.ix.values()]),
                origin_differences=[
                    dict(a=a, b=b, k=t, dmae=point(D.y[i], D.mean[a][i], D.mean[b][i])[0],
                         dgini=norm_gini(D.y[i], D.mean[a][i, 0]) - norm_gini(D.y[i], D.mean[b][i, 0]))
                    for a, b in ORIGIN_PAIRS for t, i in D.ix.items()])


def main():
    path, settings = (ROOT / 'results' / f'{name}.json' for name in ('extra_checks', 'selected_settings'))
    for p in (path, settings):
        if p.exists():
            raise FileExistsError(p)
    blocks = dict(contrasts=(contrast, PAIRS), views=(view, VIEWS),
                  corrected=(corrected, [(b, c, s) for b, c in (('RFM-NN+', False), ('RFM-NN+', True), ('History', False))
                                         for s in ('fixed', 'independent')]),
                  rmse=(rmse, [('HT+', 'RFM-NN+'), ('HT', 'LSTM'), ('HT', 'History')]))
    start, result = time.perf_counter(), {}
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:      # every comparison has its own fixed seed
        jobs = {site: dict(first=pool.submit(descriptive, site),
                           **{name: [pool.submit(f, site, *args) for args in items] for name, (f, items) in blocks.items()})
                for site in ('UK', 'CJ')}
        for site, job in jobs.items():
            result[site] = job.pop('first').result() | {name: [j.result() for j in fs] for name, fs in job.items()}
    with path.open('x', encoding='utf-8') as fp:
        json.dump(result, fp, indent=1, default=float, allow_nan=False)
    with settings.open('x', encoding='utf-8') as fp:
        json.dump({site: selected_settings(site) for site in result}, fp, indent=1, default=lambda x: x.item())
    print('Created', path, 'in', round(time.perf_counter() - start), 'seconds')


if __name__ == '__main__':
    main()
