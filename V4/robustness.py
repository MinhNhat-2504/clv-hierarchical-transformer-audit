"""Additional JLISS benchmarks. Keep the original runs read-only."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev
import run
from run import optuna, torch

ROOT = Path(__file__).resolve().parent
SITES = ('UK', 'CJ')
KEYS = ['id', 'date']
PLUS = ['RF', 'LightGBM', 'XGBoost', 'RFM-NN', 'HT']
# gap_mean is stored and checked, but is an exact function of age, r and freq.
FEATURES = ['r', 'freq', 'total', 'tenure', 'freq_all', 'total_all', 'age',
            'gap_cv', 'inv_value', 'lines_per_inv', 'n_products', 'trend']


def save_frame(frame, path):
    """Publish complete files only. Never replace an earlier result."""
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.rename(path)


def extra_features(site, d):
    a = run.read(site)
    h = pd.Timedelta(days=run.SETTINGS[site]['h'])
    rows = []
    for date, cohort in d.groupby('date', sort=False):
        t = pd.Timestamp(date)
        hist = a.loc[(a.day < t) & a.id.isin(cohort.id), ['id', 'day', 'bill', 'sku', 'v']]
        window = hist[hist.day >= t - 2 * h]
        assert (hist.day < t).all() and (window.day < t).all()
        z = cohort.set_index('id')
        assert z.index.is_unique
        g = window.groupby('id')
        x = g.agg(first=('day', 'min'), last=('day', 'max'), freq=('day', 'nunique'),
                  invoices=('bill', 'nunique'), total=('v', 'sum'), lines=('v', 'size'),
                  n_products=('sku', 'nunique')).reindex(z.index)
        x['r'] = (t - x['last']).dt.days
        x['age'] = (t - x['first']).dt.days
        for col in ['r', 'freq', 'total', 'invoices', 'age']:
            np.testing.assert_allclose(x[col], z[col], rtol=1e-10, atol=1e-8)
        full = hist.groupby('id')
        x['tenure'] = (t - full.day.min()).dt.days
        x['freq_all'] = full.day.nunique()
        x['total_all'] = full.v.sum()
        days = window[['id', 'day']].drop_duplicates().sort_values(['id', 'day'])
        gaps = days.groupby('id').day.diff().dt.days.groupby(days.id)
        x['gap_mean'] = gaps.mean().fillna(x.age)
        x['gap_cv'] = (gaps.std(ddof=1) / x.gap_mean).fillna(0)
        derived = ((x.age - x.r) / (x.freq - 1).clip(lower=1)).where(x.freq > 1, x.age)
        np.testing.assert_allclose(derived, x.gap_mean)
        x['inv_value'] = x.total / x.invoices
        x['lines_per_inv'] = x.lines / x.invoices
        recent = window[window.day >= t - h].groupby('id').v.sum()
        x['trend'] = recent.reindex(z.index, fill_value=0) / (x.total + 1)
        assert (x.tenure >= x.age).all() and (x.freq_all >= x.freq).all()
        assert x.trend.between(0, 1).all()
        rows.append(x[FEATURES + ['gap_mean']].reset_index().assign(date=date))
    out = d[KEYS].merge(pd.concat(rows), on=KEYS, how='left', validate='one_to_one')
    assert np.isfinite(out[FEATURES + ['gap_mean']]).all().all()
    return out


def predict(model, d, arr, features, split, seed, params):
    a, b = run.split(d, split)
    y = d.y.to_numpy(float)
    if model in run.TREES:
        reg = run.tree(model, seed, params).fit(features[a], y[a])
        return np.maximum(0, reg.predict(features[b]))
    x = np.sign(features) * np.log1p(np.abs(features))
    sd = x[a].std(axis=0)
    x = (x - x[a].mean(axis=0)) / np.where(sd > 0, sd, 1)
    tensors = [x, arr['inv'], arr['prod'], arr['num']]

    def subset(mask):
        return [torch.as_tensor(v[mask], device=run.DEV, dtype=torch.long if i == 2 else torch.float32)
                for i, v in enumerate(tensors)]

    return run.fit_neural(model, seed, subset(a), subset(b), y[a], rfm_dim=x.shape[1], **params)


def train_plus(site):
    out = ROOT / 'preds' / 'rfmplus' / site
    parts = out / '_parts'
    parts.mkdir(parents=True, exist_ok=True)
    d, arr = run.load(site)
    path = out / 'features.csv'
    if not path.exists():
        save_frame(extra_features(site, d), path)
    f = pd.read_csv(path, float_precision='round_trip')
    assert f[KEYS].equals(d[KEYS]) and not f.duplicated(KEYS).any()
    x = f[FEATURES].to_numpy(float)
    assert x.shape[1] == 12 and np.isfinite(x).all()
    print(site, 'features verified', x.shape, flush=True)
    yv = d.loc[d.k == 2, 'y'].to_numpy()
    for model in PLUS:
        label = model + '+'
        dest = out / f'{label}.csv'
        if dest.exists():
            continue

        def objective(t):
            params = run.space(model, t)
            err = np.abs(predict(model, d, arr, x, 2, 17, params) - yv).mean()
            print(site, label, 'trial', t.number, err, flush=True)
            return err

        study = optuna.create_study(study_name=label, storage=f'sqlite:///{(out / "optuna.db").as_posix()}',
                                    sampler=optuna.samplers.TPESampler(seed=23, n_startup_trials=6),
                                    load_if_exists=True)
        done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        if done < run.TRIALS:
            study.optimize(objective, n_trials=run.TRIALS - done)
        trials = study.trials_dataframe().query("state == 'COMPLETE'")
        assert len(trials) == run.TRIALS
        report = out / f'{label}_trials.csv'
        if not report.exists():
            save_frame(trials.assign(selected=trials.number == study.best_trial.number), report)
        params = run.space(model, optuna.trial.FixedTrial(study.best_params))
        pred = d.loc[d.k >= 3, KEYS].reset_index(drop=True)
        for seed in run.SEEDS:
            path = parts / f'{label}_{seed}.npy'
            if not path.exists():
                values = predict(model, d, arr, x, 3, seed, params)
                assert np.isfinite(values).all()
                tmp = path.with_suffix('.tmp.npy')
                np.save(tmp, values)
                tmp.rename(path)
            pred[str(seed)] = np.load(path)
            print(site, label, 'seed', seed, flush=True)
        pred['mean'] = pred[ev.SEEDS].mean(axis=1)
        save_frame(pred, dest)


def test_frame(site, models):
    """Read only the frozen test predictions needed for paired comparisons."""
    d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv').query('k >= 3').reset_index(drop=True)
    assert not d.duplicated(KEYS).any()
    baseline = pd.read_csv(ROOT / 'results' / 'metrics.csv')
    for model in models:
        name = model.replace('/', '_')
        p = pd.read_csv(ROOT / 'preds' / site / f'{name}.csv', usecols=KEYS + ['mean'])
        assert p[KEYS].equals(d[KEYS]) and np.isfinite(p['mean']).all()
        d[model] = p['mean']
        original = baseline[(baseline.site == site) & (baseline.model == model)].iloc[0]
        np.testing.assert_allclose((d[model] - d.y).abs().mean(), original.MAE, rtol=1e-10)
    return d


def paired_mae(d, labels):
    """Additional descriptive intervals for each enhanced model minus its base."""
    _, inv = np.unique(d.id, return_inverse=True)
    counts = np.bincount(inv)
    n = len(counts)
    weights = np.random.default_rng(2026).multinomial(n, np.ones(n) / n, size=ev.B)
    errors = []
    for name in labels:
        diff = (d.y - d[name]).abs() - (d.y - d[name[:-1]]).abs()
        errors.append(np.bincount(inv, weights=diff, minlength=n))
    sums = np.stack(errors, axis=1)
    boot = (weights @ sums) / (weights @ counts)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(reference=labels, base=[m[:-1] for m in labels],
                             dMAE_vs_base=sums.sum(0) / len(d), base_low=lo, base_high=hi))


def score_plus(site):
    out = ROOT / 'preds' / 'rfmplus' / site
    d = test_frame(site, PLUS)
    preds, reports = {}, []
    for model in PLUS:
        label = model + '+'
        p = pd.read_csv(out / f'{label}.csv')
        assert p[KEYS].equals(d[KEYS]) and np.isfinite(p[ev.SEEDS]).all().all()
        # XGBoost checkpoints and their row means are float32. Check exact
        # round trips in their native dtype, then score CSVs as in evaluate.py.
        original = pd.DataFrame({s: np.load(out / '_parts' / f'{label}_{s}.npy') for s in ev.SEEDS})
        original['mean'] = original.mean(axis=1)
        stored = pd.read_csv(out / f'{label}.csv', dtype=original.dtypes.to_dict(),
                             float_precision='round_trip')
        np.testing.assert_array_equal(original.to_numpy(), stored[original.columns].to_numpy())
        d[label] = p['mean']
        preds[label] = p
        t = pd.read_csv(out / f'{label}_trials.csv')
        assert t.number.is_unique and len(t) == run.TRIALS and t.state.eq('COMPLETE').all()
        assert t.selected.sum() == 1 and t.loc[t.selected, 'value'].item() == t.value.min()
        cols = ['number', 'value', 'selected'] + [c for c in t if c.startswith('params_')]
        reports.append(t[cols].rename(columns={'value': 'val_mae'}).assign(site=site, model=label))
    labels = list(preds)
    metrics, seeds = ev.metrics(site, d, preds)
    tests = ev.tests(site, d, references=labels)
    tests = tests.merge(paired_mae(d, labels), on='reference', validate='one_to_one')
    return dict(metrics=pd.DataFrame(metrics[:len(labels)]), seeds=pd.DataFrame(seeds),
                tests=tests, trials=pd.concat(reports, ignore_index=True))


def publish(prefix, scorer, outputs):
    files = {k: ROOT / 'results' / f'{prefix}_{k}.csv' for k in outputs}
    if any(p.exists() for p in files.values()):
        raise FileExistsError(f'Refusing to overwrite {prefix} outputs')
    scores = [scorer(site) for site in SITES]
    for k, path in files.items():
        data = pd.concat([site[k] for site in scores], ignore_index=True)
        save_frame(data, path)
        print(path.name, len(data), flush=True)
        if k == 'tests':
            print(data.round(5).to_string(index=False), flush=True)


def bgnbd_full(site, d):
    """BG/NBD + Gamma-Gamma fitted on each test cohort's entire available history (repeat purchase days)."""
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from scipy.special import hyp2f1
    from scipy.stats import nbinom
    a = run.read(site)
    h = run.SETTINGS[site]['h']
    preds = []
    for date, z in d[d.k >= 3].groupby('date', sort=False):
        t = pd.Timestamp(date)
        hist = a.loc[(a.day < t) & a.id.isin(z.id), ['id', 'day', 'v']]
        assert (hist.day < t).all() and hist.id.nunique() == len(z)
        print(site, date, 'first available', a.day.min(), 'days', (t - a.day.min()).days, flush=True)
        daily = hist.groupby(['id', 'day']).v.sum().reset_index()
        g = daily.groupby('id')
        z = z.set_index('id')
        x = (g.size().reindex(z.index) - 1).astype(float)
        first_day = g.day.min().reindex(z.index)
        age = (t - first_day).dt.days.astype(float)
        rec = (g.day.max().reindex(z.index) - first_day).dt.days.astype(float)
        assert (age >= z.age).all() and (x >= z.freq - 1).all()
        np.testing.assert_array_equal(age - rec, z.r)
        first = g.v.first().reindex(z.index)
        val = (g.v.sum().reindex(z.index) - first) / x.clip(lower=1)
        bg = BetaGeoFitter(0.001).fit(x, rec, age, tol=1e-10,
                                      bounds=[(None, None)] * 2 + [(np.log(0.001), None)] * 2)
        gg = GammaGammaFitter(0).fit(x[x > 0], val[x > 0], q_constraint=True, tol=1e-5)
        r_, alpha, A, B = bg.params_
        c = A + B + x - 1
        f = hyp2f1(r_ + x, B + x, c, h / (alpha + age + h))
        count = c / (A - 1) * (1 - f * ((alpha + age) / (alpha + age + h)) ** (r_ + x)) \
            * bg.conditional_probability_alive(x, rec, age)
        with np.errstate(invalid='ignore', divide='ignore'):
            ref = bg.predict(h, x, rec, age)
        good = np.isfinite(ref)
        np.testing.assert_allclose(count[good], ref[good], rtol=1e-6, atol=1e-7)
        if (~good).any():   # Lifetimes returns NaN when the hypergeometric term is negative (x=0)
            assert (x[~good] == 0).all()
            prob = (alpha + age[~good].values) / (alpha + age[~good].values + h)
            j = np.arange(400)
            alt = nbinom.sf(j, r_, prob[:, None]) @ np.r_[1.0, np.cumprod((B + j[:-1]) / (A + B + j[:-1]))]
            np.testing.assert_allclose(count[~good], alt, rtol=1e-6, atol=1e-7)
        p = count * gg.conditional_expected_average_profit(x, val)
        assert np.isfinite(p).all() and p.min() >= 0
        print(site, date, len(z), 'nonfinite lifetimes:', int((~good).sum()), flush=True)
        preds.append(pd.DataFrame({'id': z.index, 'date': date, 'mean': p.values}))
    return pd.concat(preds)


def score_bgfull(site):
    name = 'BG/NBD-full'
    out = ROOT / 'preds' / 'bgfull' / site
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'BG_NBD-full.csv'
    d = test_frame(site, ['HT', 'BG/NBD+GG'])
    if not path.exists():
        preds = d[KEYS].merge(bgnbd_full(site, d), how='left', on=KEYS, validate='one_to_one')
        assert np.isfinite(preds['mean']).all()
        save_frame(preds, path)
    p = pd.read_csv(path)
    assert p[KEYS].equals(d[KEYS]) and np.isfinite(p['mean']).all()
    d[name] = p['mean']
    metrics, _ = ev.metrics(site, d, {name: p})
    # These two contrasts have different targets but form one Holm family.
    tests = pd.concat([ev.tests(site, d, 'HT', [name]),
                       ev.tests(site, d, name, ['BG/NBD+GG'])], ignore_index=True)
    tests['p_holm'] = ev.holm(tests.p.values)
    return dict(metrics=pd.DataFrame(metrics[:1]), tests=tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['rfmplus', 'score-plus', 'bgfull'])
    parser.add_argument('site', nargs='?', choices=SITES)
    args = parser.parse_args()
    if args.task == 'bgfull':
        return publish('bgfull', score_bgfull, ['metrics', 'tests'])
    if args.task == 'score-plus':
        return publish('rfmplus', score_plus, ['metrics', 'seeds', 'tests', 'trials'])
    if not args.site:
        parser.error('rfmplus requires a site')
    if os.environ.get('CLV_RUN') != '1':
        parser.error('launch training with retry.sh')
    train_plus(args.site)


if __name__ == '__main__':
    main()
