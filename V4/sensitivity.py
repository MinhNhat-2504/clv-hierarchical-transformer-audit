"""Score the post hoc HT search without changing the primary benchmark files."""
import json

import numpy as np
import pandas as pd

import evaluate as ev


def trials(site, model, folder):
    df = pd.read_csv(folder / 'HT_trials.csv')
    cfg = json.loads((folder / 'HT.json').read_text())
    if len(df) != 20 or not df.number.is_unique or not df.state.eq('COMPLETE').all():
        raise ValueError(f'Incomplete study: {site} {model}')
    if not np.isfinite(df.value).all():
        raise ValueError('Non-finite validation score')
    best = df.loc[df.value.idxmin()]
    np.testing.assert_allclose(cfg['val_mae'], best.value)
    for key, value in cfg['params'].items():
        np.testing.assert_allclose(value, best['params_' + key])
    cols = ['number', 'value'] + [c for c in df if c.startswith('params_')]
    return (df[cols].rename(columns={'value': 'val_mae'})
            .assign(site=site, model=model, selected=df.number == best.number))


def score(site):
    base = ev.ROOT / 'preds'
    folder = base / 'expanded' / site
    primary = trials(site, 'HT', base / site)
    expanded = trials(site, 'HT-ext', folder)
    if not ((expanded.params_width == 128) & (expanded.params_epochs == 60)).any():
        raise ValueError('Missing joint boundary trial')
    d, _ = ev.load(site)
    keys = ['id', 'date']
    p = pd.read_csv(folder / 'HT.csv')
    if p.duplicated(keys).any() or not p[keys].equals(d[keys]):
        raise ValueError(f'Invalid test keys: {site}')
    for seed in ev.SEEDS:
        np.testing.assert_allclose(p[seed], np.load(folder / '_parts' / f'HT_{seed}.npy'))
    if not np.isfinite(p[ev.SEEDS + ['mean']]).all().all():
        raise ValueError('Non-finite predictions')
    np.testing.assert_allclose(p[ev.SEEDS].mean(axis=1), p['mean'])
    d = d[keys + ['y', 'k', 'HT', 'RFM-NN', 'LSTM']].copy()
    d['HT-ext'] = p['mean']
    metrics, seeds = ev.metrics(site, d, {'HT-ext': p})
    # ev.tests only considers reference models present in d. Holm family = 3.
    tests = ev.tests(site, d, target='HT-ext')
    if set(tests.reference) != {'HT', 'RFM-NN', 'LSTM'}:
        raise ValueError('Unexpected sensitivity comparisons')
    return dict(metrics=pd.DataFrame(metrics[:1]), seeds=pd.DataFrame(seeds),
                tests=tests, trials=pd.concat([primary, expanded]))


if __name__ == '__main__':
    scores = [score(site) for site in ('UK', 'CJ')]
    for name in scores[0]:
        out = pd.concat([site[name] for site in scores], ignore_index=True)
        out.to_csv(ev.ROOT / 'results' / f'sensitivity_{name}.csv', index=False)
        print((out[out.selected] if name == 'trials' else out).round(5).to_string(index=False))
