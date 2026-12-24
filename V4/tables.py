"""Tables and figures for paper.py, generated from results/* and cohorts/*.csv.

JLISS style: title-case captions, no table notes, two decimals for statistics,
three-decimal p-values without a leading zero, bold instead of symbols.
A cell value starting with '**' is set in bold.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
SITES = [('UK', 'UK (Online Retail II)', '£'), ('CJ', 'CJ (Complete Journey)', '$')]
ORDER = ['History', 'BG/NBD+GG', 'RF', 'LightGBM', 'XGBoost', 'RFM-NN', 'LSTM', 'HT-orig', 'HT-seq', 'HT']
MINUS = '−'
NBSP = '\u00a0'


def num(x, k=2, sign=False):
    x = 0.0 if round(x, k) == 0 else x      # no negative zero
    s = f'{x:+,.{k}f}' if sign else f'{x:,.{k}f}'
    return s.replace('-', MINUS)


def pval(p):
    if p < .001:
        return f'<{NBSP}.001'
    return f'{p:.3f}'.lstrip('0') if p < 1 else '1.000'


def interval(lo, hi, k=2):
    return f'[{num(lo, k)},{NBSP}{num(hi, k)}]'


def estimate(x, lo, hi, k=2):
    return f'{num(x, k, True)} {interval(lo, hi, k)}'


def load_json(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


def holm_large(families):
    """Holm-adjusted sign-flip p-values with 500,000 draws, keyed by (site, target, reference)."""
    checks = load_json('review_checks.json')
    out = {}
    for site, _, _ in SITES:
        for r in checks[site]['inference_check']:
            if r['family'] in families:
                key = (site, r['target'], r['reference'])
                assert key not in out, key
                out[key] = r['holm_large']
    return out


def table_cohorts(table, figure, add):
    rows = [['Dataset', 'Observation / outcome window (days)', 'Development origins', 'Test origins',
             'Customers per test origin', 'Test forecasts', 'Outcome revenue, mean (SD)',
             'Zero outcomes', 'Single-invoice forecasts']]
    for site, label, cur in SITES:
        d = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
        t = d[d.k >= 3]
        dev = sorted(d[d.k < 3].date.unique())
        test = sorted(t.date.unique())
        n = t.groupby('date').size()
        h = {'UK': '180 / 90', 'CJ': '90 / 45'}[site]
        rows.append([label, h, f'{dev[0]} to {dev[-1]}', f'{test[0]} to {test[-1]}', f'{n.min():,}–{n.max():,}',
                     f'{len(t):,}', f'{cur}{num(t.y.mean())} ({num(t.y.std())})', f'{(t.y == 0).mean():.1%}',
                     f'{(t.invoices == 1).mean():.1%}'])
    table('Table 1. Rolling-Origin Cohorts', rows, [1.95, 2.13, 1.95, 1.95, 1.82, 1.38, 1.9, 2.07, 1.35], size=8.5)


def table_models(table, figure, add):
    rows = [['Model', 'Inputs', 'Method', 'Role'],
            ['Zero forecast', 'None', 'Zero for every customer', 'Reference point'],
            ['History', 'Spending in the window', 'Spending rate times outcome window', 'Benchmark'],
            ['BG/NBD+GG', 'Purchase days and spending', 'Probabilistic model, refitted at each origin', 'Benchmark'],
            ['RF, LightGBM, XGBoost', 'RFM features', 'Tree ensembles', 'Benchmarks'],
            ['RFM-NN', 'RFM features', 'Small network', 'Benchmark'],
            ['LSTM', 'Invoices, lines and RFM features', 'Recurrent network', 'Benchmark'],
            ['HT', 'Invoices, lines and RFM features', 'Attention over lines and invoices', 'Model under test'],
            ['HT-seq', 'Invoices and lines', 'HT without the RFM branch', 'Variant of HT'],
            ['HT-orig', 'Last 20 line revenues', 'Prototype architecture and training', 'Prototype'],
            ['Names ending in +', '12 summaries instead of RFM features', 'As the model without the plus sign', 'Robustness check'],
            ['BG/NBD+GG (full history)', 'All purchases before the origin', 'As BG/NBD+GG', 'Robustness check'],
            ['Matched, retuned control', 'As HT+', 'HT+ without attention', 'Ablation']]
    table('Table 2. Forecasting Models and Their Inputs', rows, [3.6, 4.93, 5.34, 2.63], size=8.5)


def table_audit(table, figure, add):
    a = pd.read_csv(RES / 'audit.csv')
    o = a[a.split == 42].set_index('model')
    agg = a.groupby('model').agg(MAE=('MAE', 'mean'), MAEsd=('MAE', 'std'), R2=('R2', 'mean'),
                                 R2min=('R2', 'min'), R2max=('R2', 'max'), n=('split', 'size'))
    names = {'RF': 'Random forest (RFM)', 'XGBoost': 'XGBoost (RFM)', 'History': 'Spending rate (History)',
             'Zero': 'Zero forecast', 'A0': 'Prototype A0: original input',
             'A1': 'Prototype A1: first 20 pre-cutoff lines', 'A2': 'Prototype A2: last 20 pre-cutoff lines',
             'A3': 'Prototype A3: A2 with training-only scaler'}
    reported = {'RF': (1101.94, 0.2874), 'XGBoost': (1413.92, -2.0043), 'A0': (1303.57, -0.0127)}
    rows = [['Model', 'Reported MAE', 'Reported R²', f'MAE, split{NBSP}42', f'R², split{NBSP}42', 'MAE, mean (SD)',
             'R², mean [min, max]', 'Splits']]
    for m, label in names.items():
        r, g = o.loc[m], agg.loc[m]
        rep = reported.get(m)
        rows.append([label, num(rep[0]) if rep else '–', num(rep[1]) if rep else '–', num(r.MAE), num(r.R2),
                     f'{num(g.MAE)} ({num(g.MAEsd)})', f'{num(g.R2)} {interval(g.R2min, g.R2max)}', int(g.n)])
    table('Table 3. Audit of the Prototype at a Single Cutoff (Online Retail II, Revenue in £)', rows,
          [5.2, 1.4, 1.4, 1.35, 1.2, 2.4, 2.75, .9], size=8)


def table_main(table, figure, add):
    m = pd.concat([pd.read_csv(RES / f'{prefix}metrics.csv') for prefix in ('', 'sensitivity_')])
    s = pd.concat([pd.read_csv(RES / f'{prefix}seeds.csv') for prefix in ('', 'sensitivity_')])
    sd = s.groupby(['site', 'model']).MAE.std()
    extra = load_json('extra_checks.json')
    rows = [['Data', 'Model', 'MAE', 'SD across seeds', 'RMSE', 'R²', 'Gini (×100)', 'Top-decile lift', 'Sales ratio',
             'Period sales error (%)', 'MAE at equal sales']]
    for site, label, cur in SITES:
        x = m[m.site == site].set_index('model')
        c = pd.read_csv(ROOT / 'cohorts' / f'{site}.csv')
        y = c[c.k >= 3].y
        x.loc['Zero', 'R2'] = 1 - (y ** 2).sum() / ((y - y.mean()) ** 2).sum()
        for k, mod in enumerate(ORDER + ['HT-ext', 'Zero']):
            if mod not in x.index:
                continue
            r = x.loc[mod]
            # A zero forecast misses every period total by 100% and cannot be rescaled to equal sales.
            e = extra[site]['models'].get(mod, dict(period_error=100., mae_equal_sales=np.nan, mae=r.MAE, ratio=0.))
            np.testing.assert_allclose([e['mae'], e['ratio']], [r.MAE, r.Ratio], atol=1e-6)
            dash = lambda v, f=1: '–' if pd.isna(v) else num(v * f)
            rows.append([f'{site} ({cur})' if k == 0 else '', 'Zero forecast' if mod == 'Zero' else mod, num(r.MAE), dash(sd.get((site, mod), np.nan)), num(r.RMSE),
                         dash(r.R2), dash(r.Gini, 100), dash(r.Lift), num(r.Ratio), num(e['period_error'], 1),
                         dash(e['mae_equal_sales'])])
    table('Table 4. Out-of-Time Accuracy on the Five Test Origins (UK in £, CJ in $)', rows,
          [1.15, 2.05, 1.3, 1.6, 1.5, 1.2, 1.3, 1.65, 1.1, 1.9, 1.75], size=8.5)


def table_tests(table, figure, add):
    t = pd.read_csv(RES / 'tests.csv')
    p = holm_large({'tests'})
    rows = [['Reference', 'UK MAE difference (£)', 'p', 'UK Gini (×100) difference',
             'CJ MAE difference ($)', 'p', 'CJ Gini (×100) difference']]
    for ref in [m for m in ORDER if m != 'HT']:
        row = [ref]
        for site, _, _ in SITES:
            r = t[(t.site == site) & (t.reference == ref)].iloc[0]
            row += [estimate(r.dMAE, r.low, r.high), pval(p[site, 'HT', ref]),
                    estimate(100 * r.dGini, 100 * r.glow, 100 * r.ghigh)]
        rows.append(row)
    table('Table 5. Paired Differences, HT Minus Each Reference Model, with 95% Intervals', rows,
          [1.88, 3.3, .95, 3.2, 3.02, .95, 3.2], size=8)


def table_robust(table, figure, add):
    """Each model against its own RFM version, or the windowed version for BG/NBD+GG. All intervals come from extra_checks.json."""
    m = pd.concat([pd.read_csv(RES / f'{name}_metrics.csv') for name in ('rfmplus', 'bgfull')])
    m = m.set_index(['site', 'model'], verify_integrity=True)
    extra = load_json('extra_checks.json')
    rows = [['Data', 'Model', 'MAE', 'MAE change', 'Sales ratio', 'MAE at equal sales', 'Gini (×100)', 'Gini (×100) change']]
    for site, _, cur in SITES:
        change = {(c['a'], c['b']): c for c in extra[site]['contrasts']}
        for k, model in enumerate(['RF+', 'LightGBM+', 'XGBoost+', 'RFM-NN+', 'HT+', 'BG/NBD-full']):
            r, e = m.loc[(site, model)], extra[site]['models'][model]
            np.testing.assert_allclose([e['mae'], e['ratio'], e['gini']], [r.MAE, r.Ratio, 100 * r.Gini], atol=1e-6)
            c = change[model, 'BG/NBD+GG' if model == 'BG/NBD-full' else model[:-1]]
            rows.append([f'{site} ({cur})' if k == 0 else '', 'BG/NBD+GG (full history)' if model == 'BG/NBD-full' else model,
                         num(r.MAE), estimate(c['dmae'], c['low'], c['high']), num(r.Ratio), num(e['mae_equal_sales']),
                         num(100 * r.Gini), estimate(c['dgini'], c['g_low'], c['g_high'])])
    table('Table 6. Effect of Richer Inputs Relative to the RFM or Windowed Version, with 95% Intervals', rows,
          [1.05, 3.42, 1.15, 3.2, 1.15, 1.9, 1.35, 2.9], size=8)


def table_noattn(table, figure, add):
    m = pd.read_csv(RES / 'ablation20_metrics.csv').set_index(['site', 'config'], verify_integrity=True)
    c = pd.read_csv(RES / 'ablation20_contrasts.csv').set_index(['site', 'contrast'], verify_integrity=True)
    rows = [['Data', 'Settings selected for', 'Model', 'MAE', 'SD across seeds', 'Sales ratio', 'MAE at equal sales', 'Gini (×100)']]

    def difference(site, contrast, target, reference):
        a = c.loc[(site, contrast)]
        assert (a.target, a.reference) == (target, reference)
        for col, d in (('MAE', a.dMAE), ('MAE_equal', a.dMAE_equal), ('Gini', a.dGini)):
            np.testing.assert_allclose(m.loc[(site, target), col] - m.loc[(site, reference), col], d, atol=1e-8)
        return [estimate(a.dMAE, a.low, a.high), '–', '–', estimate(a.dMAE_equal, a.eq_low, a.eq_high),
                estimate(100 * a.dGini, 100 * a.glow, 100 * a.ghigh)]

    for site, _, cur in SITES:
        for contrast, name, settings in (('A', 'own', 'HT+'), ('B', 'ctrl', 'Control')):
            pair = f'HT+_{name}', f'control_{name}'
            for config, label in zip(pair, ('HT+', 'Matched control' if contrast == 'A' else 'Retuned control')):
                r = m.loc[(site, config)]
                first = config.startswith('HT+')
                rows.append([f'{site} ({cur})' if first and contrast == 'A' else '', settings if first else '', label, num(r.MAE),
                             num(r.seed_sd), num(r.Ratio), num(r.MAE_equal), num(100 * r.Gini)])
            rows.append(['', '', 'Difference'] + difference(site, contrast, *pair))
        rows.append(['', 'Each version', 'Difference'] + difference(site, 'C', 'HT+_own', 'control_ctrl'))
    table('Table 7. Attention Ablation with 20 Training Seeds (Differences with 95% Intervals)', rows,
          [1.05, 1.95, 2.4, 3.05, 1.45, 1.05, 3.05, 2.5], size=8)


def table_updates(table, figure, add):
    """Simple rules and learned models, frozen after the development origins and updated at each test origin."""
    extra, simple, new = (load_json(f'{name}.json') for name in ('extra_checks', 'simple_checks', 'updates'))
    names = {'LightGBM-2S': 'Two-stage LightGBM', 'LightGBM-TW': 'Tweedie LightGBM'}
    heads = ['MAE ({}), frozen', 'MAE ({}), updated', 'sales ratio', 'Gini (×100)']
    rows = [['Model'] + [f'{site} {h.format(cur)}' for site, _, cur in SITES for h in heads]]
    for model in ['History', 'Scaled History', 'LightGBM-2S', 'LightGBM-TW', 'RFM-NN', 'LSTM', 'HT',
                  'LightGBM-2S+', 'LightGBM-TW+', 'RFM-NN+', 'HT+']:
        base = model.rstrip('+')
        row = [names.get(base, base) + '+' * model.endswith('+')]
        for site, _, _ in SITES:
            old = simple[site]['models'].get(model) or extra[site]['models'][model]
            now = new[site]['models'].get(model)
            row += [num(old['mae']), num(now['mae']) if now else '–', num((now or old)['ratio']), num((now or old)['gini'])]
        rows.append(row)
    table('Table 8. Simple Rules and Learned Models, Frozen and Updated over Time', rows,
          [3.3, 1.75, 1.75, 1.45, 1.6, 1.75, 1.75, 1.45, 1.6], size=8)


def figure_design(table, figure, add):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyArrowPatch

    stages = [
        ('Audit the prototype', 'Check transaction dates', 'Repeat splits and seeds'),
        ('Roll forecast origins', 'UK and CJ separately', 'Fit → validate → refit'),
        ('Forecast revenue', 'Compare ten models', 'Score at five origins'),
        ('Test differences', 'Resample customers', 'Adjust p-values (Holm)'),
        ('Probe the results', 'Enrich the summaries', 'Remove attention'),
    ]
    half, title_size, text_size = .46, 9.0, 8.6
    fig = plt.figure(figsize=(7.05, 0.96))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, len(stages)), ylim=(0, 1))
    ax.axis('off')
    for i, (title, first, second) in enumerate(stages):
        x = i + 0.5
        color = '#284961' if i == 0 else '#155D63'
        ax.add_patch(Rectangle((x - half, .06), 2 * half, .88, fc='#F1F5F7', ec=color, lw=.65))
        ax.add_patch(Rectangle((x - half, .59), 2 * half, .35, fc=color, ec='none'))
        for y, label in [(.765, title), (.425, first), (.205, second)]:
            t = ax.text(x, y, label, ha='center', va='center', family='Times New Roman',
                        fontsize=title_size if label == title else text_size,
                        color='white' if label == title else '#152A36',
                        weight='bold' if label == title else 'normal')
            box = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
            assert x - half + .02 < box.x0 and box.x1 < x + half - .02, f'"{label}" does not fit its box'
        if i:
            ax.add_patch(FancyArrowPatch((i - .038, .5), (i + .036, .5), arrowstyle='-|>',
                                         mutation_scale=9, color='#284961', shrinkA=0, shrinkB=0))
    out = RES / 'figure1.png'
    fig.savefig(out, dpi=400)
    plt.close(fig)
    figure(out, 'Fig. 1: Study Design', width=16.4)


def figure_seeds(table, figure, add, width=15.5, height=2.05):
    """HT-orig is left out because its errors would stretch both axes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10})
    s = pd.read_csv(RES / 'seeds.csv')
    m = pd.read_csv(RES / 'metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height))
    models = [x for x in ORDER if x in set(m.model) and x != 'HT-orig']
    limits = {'UK': (440, 545), 'CJ': (98, 125)}
    for ax, (site, label, cur) in zip(axes, SITES):
        x = m[m.site == site].set_index('model').MAE
        y = np.arange(len(models))
        ax.scatter(x[models], y, color='#2b5c8a', zorder=3, s=22, label='Seed-averaged forecast')
        for i, k in enumerate(models):
            v = s[(s.site == site) & (s.model == k)].MAE
            assert v.between(*limits[site]).all() and limits[site][0] < x[k] < limits[site][1]
            if len(v):
                ax.scatter(v, [i] * len(v), color='#c0504d', s=9, alpha=0.7, zorder=2,
                           label='Single fit' if i == len(models) - 1 else None)
        for k, style in (('History', ':'), ('BG/NBD+GG', '--')):
            ax.axvline(x[k], color='black' if k == 'History' else 'grey', lw=0.9, ls=style, zorder=1, label=k)
        ax.set_xlim(*limits[site])
        ax.set_yticks(y, models if site == 'UK' else [''] * len(models))
        ax.set_xlabel(f'Mean absolute error ({cur})')
        ax.set_title(label, fontsize=10)
        ax.grid(axis='x', alpha=0.3)
    axes[1].legend(loc='lower right', fontsize=8.5, frameon=True, framealpha=.9, edgecolor='none', borderpad=.2, labelspacing=.25)
    fig.tight_layout()
    out = RES / 'figure2.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    figure(out, 'Fig. 2: Test Mean Absolute Error of Seed-Averaged Forecasts and Single Fits', width=width)
