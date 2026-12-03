#!/usr/bin/env python3
"""
C44: complete the grids the figures show.

    python analytics/c44.py --design-identity <stored pilot_d json> <stored pilot_c json> <out_d csv> <out_c csv>
    python analytics/c44.py --resummary-lookback <pilot D results dir> <out_csv>
    python analytics/c44.py --append-tidy-c <loggain twin results dir>      # Part A, 60 rows -> pilot_c/tidy.csv
    python analytics/c44.py --append-tidy-d <normal lookback results dir>   # Part B, 50 rows -> pilot_d/tidy.csv
    python analytics/c44.py --panel-cells <trace_dir> --index K [--alphas a,b,c]   # Part C (i), one trace
    python analytics/c44.py --merge-cells <alphas>                          # -> pilot_d/c44_panel_cells.csv
    python analytics/c44.py --report                                        # -> pilot_d/c44_report.md

--design-identity: every one of the 2,145 scenarios of the stored pilot_d/scenarios.json (before C44) is
  byte-identical (json.dumps, indent 2, key order kept) to the same scenario of the regenerated file, and the stored
  text up to its last scenario is a prefix of the new text; the same for the 2,145 scenarios of pilot_c/scenarios.json.
--resummary-lookback: the 100 Laplace and t3 lookback pickles of pilot D are summarised again with
  summarize_pilot_c.create_tidy_df on the current code; each row must equal its stored tidy row as CSV text
  (the rows the normal cells are set beside come from the same summary code).
--append-tidy-c / -d: the new tidy rows (create_tidy_df) appended; the file is written only if its existing text is
  kept byte for byte (as analytics/alpha_gap_c43.py --append-tidy).
--panel-cells: for one trace, the (market x size decile) cells of the status panel (analysis/status_panel.py):
  how many cells hold both statuses (the cells the gap uses; a cell without standalones is left out, never pooled
  with a neighbouring decile), and the standalone firm-periods per cell, overall and by decile.
--report: pilot_d/c44_report.md, the new cells beside the adjacent existing ones, and the identity counts. No reading.
"""
import csv
import io
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
import pilot_design_d as pdd  # noqa: E402

C, D = os.path.join(ROOT, 'pilot_c'), os.path.join(ROOT, 'pilot_d')
IDS_C = range(pdd.TOTAL_C, pdd.TOTAL_C_C44)      # 2145-2204, loggain twins (Part A)
IDS_D = range(pdd.TOTAL_C43, pdd.TOTAL)          # 2145-2194, normal lookback (Part B)
FAMILIES = ('normal', 'laplace', 't3')
FAMTXT = {'normal': 'normal', 'laplace': 'Laplace', 't3': 't₃'}


def load(d, i):
    import gzip
    import pickle
    with gzip.open(os.path.join(d, f'scenario_{i:04d}.pkl.gz'), 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------- identity
def _identity(stored_path, new_path, n_old, n_new):
    stored_text, new_text = open(stored_path).read(), open(new_path).read()
    stored, new = json.loads(stored_text), json.loads(new_text)
    assert len(stored) == n_old and len(new) == n_new, (len(stored), len(new))
    rows = []
    for s, n in zip(stored, new[:n_old]):
        rows.append(dict(scenario_id=s['scenario_id'], block=s['block'],
                         identical=json.dumps(s, indent=2) == json.dumps(n, indent=2),
                         differing_fields='|'.join(sorted(k for k in set(s) | set(n)
                                                          if s.get(k, '<missing>') != n.get(k, '<missing>')))))
    prefix = stored_text.rstrip()
    assert prefix.endswith('}\n]'), 'unexpected end of the stored file'
    return rows, new_text.startswith(prefix[:-2])


def design_identity(stored_d, stored_c, out_d, out_c):
    ok = True
    for name, stored, new, n_old, n_new, out in (
            ('pilot D', stored_d, os.path.join(D, 'scenarios.json'), pdd.TOTAL_C43, pdd.TOTAL, out_d),
            ('pilot C', stored_c, os.path.join(C, 'scenarios.json'), pdd.TOTAL_C, pdd.TOTAL_C_C44, out_c)):
        rows, prefix_ok = _identity(stored, new, n_old, n_new)
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        n_id = sum(r['identical'] for r in rows)
        print(f'{name}: {n_id:,}/{len(rows):,} existing scenarios byte-identical; text prefix identical: {prefix_ok}')
        ok &= n_id == len(rows) and prefix_ok
    return ok


def resummary_lookback(results_dir, out_csv):
    from summarize_pilot_c import create_tidy_df
    tidy_path = os.path.join(D, 'tidy.csv')
    text = open(tidy_path).read()
    old = pd.read_csv(tidy_path, float_precision='round_trip')
    lines = text.splitlines(True)
    pos = {i: k + 1 for k, i in enumerate(old.scenario_id)}
    ids = [int(i) for i in old.scenario_id[(old.block == 'lookback') & (old.scenario_id < pdd.TOTAL_C43)]]
    assert len(ids) == 100, len(ids)
    again = create_tidy_df([load(results_dir, i) for i in ids])
    assert list(again.columns) == list(old.columns) and list(again.scenario_id) == ids
    # the stored rows replaced by the re-summarised ones in the whole file (dtypes as when the file was written)
    whole = pd.concat([old[~old.scenario_id.isin(ids)], again]).sort_values('scenario_id', kind='stable')
    buf = io.StringIO()
    whole.to_csv(buf, index=False)
    new_lines = buf.getvalue().splitlines(True)
    rows = [dict(scenario_id=i, family=again.log_family.iloc[k], lookback=int(again.lookback.iloc[k]),
                 identical=new_lines[pos[i]] == lines[pos[i]]) for k, i in enumerate(ids)]
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    n_id = sum(r['identical'] for r in rows)
    print(f'lookback (Laplace, t3) re-summarised: {n_id}/{len(rows)} tidy rows byte-identical; '
          f'whole tidy.csv identical: {buf.getvalue() == text}')
    return n_id == len(rows)


# ---------------------------------------------------------------- tidy
def append_tidy(pdir, results_dir, ids, n_old, check):
    from summarize_pilot_c import create_tidy_df
    path = os.path.join(pdir, 'tidy.csv')
    old_text = open(path).read()
    old = pd.read_csv(path, float_precision='round_trip')
    assert len(old) == n_old and old.scenario_id.max() == n_old - 1, len(old)
    new = create_tidy_df([load(results_dir, i) for i in ids])
    assert list(new.columns) == list(old.columns), set(new.columns) ^ set(old.columns)
    assert list(new.scenario_id) == list(ids)
    check(new)
    buf = io.StringIO()
    pd.concat([old, new], ignore_index=True).to_csv(buf, index=False)
    text = buf.getvalue()
    assert text.startswith(old_text), 'existing rows would change'
    with open(path, 'w') as f:
        f.write(text)
    print(f'{path}: appended {len(new)} rows; the {n_old:,} existing rows are byte-identical')


def check_c(new):
    assert (new.decision_rule == 'loggain').all() and set(new.block) == set(pdd.TWIN_BLOCKS)
    assert sorted(new.alpha.unique()) == [0.6, 0.7, 0.8, 0.9]


def check_d(new):
    assert (new.decision_rule == 'moment').all() and (new.block == 'lookback').all()
    assert (new.log_family == 'normal').all() and sorted(new.lookback.unique()) == pdd.LOOKBACK_NORMAL


# ---------------------------------------------------------------- panel cells
def panel_cells(trace_dir, k, alphas):
    from run_traces import select, ALPHAS
    from status_panel import panel_from_trace, _fe_diff
    scenarios = json.load(open(os.path.join(D, 'scenarios.json')))
    s = select(scenarios, alphas or ALPHAS)[k]
    tag = f"{s['log_family']}_a{s['alpha']}_r{s['rep']}"
    z = np.load(os.path.join(trace_dir, tag + '.npz'))
    df = panel_from_trace(z['logshare'], z['cong'], z['floor'], z['home'], z['jump'], burn_in=s['burn_in'])
    n = df.groupby(['market', 'decile', 'member']).size().unstack('member').reindex(columns=[False, True]).fillna(0)
    n_s, n_m = n[False], n[True]
    both = (n_s > 0) & (n_m > 0)
    row = dict(family=s['log_family'], alpha=s['alpha'], rep=s['rep'], scenario_id=s['scenario_id'],
               n_cells=len(n), n_cells_both=int(both.sum()), n_cells_no_standalone=int((n_s == 0).sum()),
               n_cells_no_member=int((n_m == 0).sum()),
               standalone_fp_total=int(n_s.sum()), member_fp_total=int(n_m.sum()),
               standalone_share=float(n_s.sum() / (n_s.sum() + n_m.sum())),
               member_fp_in_used_cells=float(n_m[both].sum() / n_m.sum()) if n_m.sum() else np.nan,
               standalone_per_cell_median=float(n_s.median()), standalone_per_cell_p10=float(n_s.quantile(0.1)),
               standalone_per_cell_min=int(n_s.min()),
               standalone_per_used_cell_median=float(n_s[both].median()) if both.any() else np.nan,
               cells_lt10_standalone=int((n_s < 10).sum()), cells_lt100_standalone=int((n_s < 100).sum()),
               diff_fe_mean=_fe_diff(df, 'mean')[0])
    dec = n_s.groupby(level='decile')
    for d in range(1, 11):
        row[f'standalone_per_cell_median_dec{d}'] = float(dec.median().get(d, np.nan))
        row[f'cells_no_standalone_dec{d}'] = int((n_s.xs(d, level='decile') == 0).sum())
    out = os.path.join(D, 'panel', tag + '_cells.csv')
    pd.DataFrame([row]).to_csv(out, index=False)
    print(tag, {c: row[c] for c in ('n_cells_both', 'n_cells_no_standalone', 'standalone_per_cell_median',
                                    'standalone_per_cell_min', 'member_fp_in_used_cells')}, flush=True)


def merge_cells(alphas):
    from run_traces import tags
    parts = [os.path.join(D, 'panel', t + '_cells.csv') for t in tags(alphas)]
    df = pd.concat([pd.read_csv(p) for p in parts]).sort_values(['family', 'alpha', 'rep'])
    df.to_csv(os.path.join(D, 'c44_panel_cells.csv'), index=False)
    print('wrote pilot_d/c44_panel_cells.csv', len(df))


# ---------------------------------------------------------------- report
def _med(df, by, col):
    return df.groupby(by)[col].median()


def report():
    td, tc = pd.read_csv(os.path.join(D, 'tidy.csv')), pd.read_csv(os.path.join(C, 'tidy.csv'))
    out = ['# C44: complete the grids the figures show', '',
           'Medians over 5 reps (Parts A, B) and means over the 3 traced reps (Part C, as Tables 4, A14–A17). '
           'Pilot D, power law, main IQR range, T = 11,000, retained window 8,000–11,000. New cells are marked *.', '']

    # Part A
    out += ['## Part A: loggain twin at α = 0.6–0.9', '',
            'K (mean members per conglomerate). Moment: pilot D blocks `main` (α = 0.5), `alpha-gap` (0.6–0.8), '
            '`alpha-0.9`. Loggain: pilot C block `main` (α = 0.5) and the C44 twins (pilot C ids 2145–2204, blocks '
            '`alpha-gap`, `alpha-0.9`; same seeds). Pooled capital share and Hill exponent beside.', '',
            '| family | α | K moment | K loggain | loggain / moment | pooled share moment | pooled share loggain '
            '| Hill moment | Hill loggain |', '|---|---|---|---|---|---|---|---|---|']
    blocks = ['main', 'alpha-gap', 'alpha-0.9']
    m = td[(td.cost_type == 'power_law') & td.block.isin(blocks) & (td.decision_rule == 'moment') & (td.alpha >= 0.5)]
    l_ = tc[(tc.cost_type == 'power_law') & tc.block.isin(blocks) & (tc.decision_rule == 'loggain') & (tc.alpha >= 0.5)]
    for fam in FAMILIES:
        for a in (0.5, 0.6, 0.7, 0.8, 0.9):
            mm, ll = m[(m.log_family == fam) & (m.alpha == a)], l_[(l_.log_family == fam) & (l_.alpha == a)]
            assert len(mm) == 5 and len(ll) == 5, (fam, a, len(mm), len(ll))
            km, kl = mm.K_mean.median(), ll.K_mean.median()
            star = '*' if a > 0.5 else ''
            out.append(f'| {FAMTXT[fam]} | {a:.1f}{star} | {km:.2f} | {kl:.2f} | {kl / km:.3f} | '
                       f'{mm.cong_capital_share_median.median():.3f} | {ll.cong_capital_share_median.median():.3f} | '
                       f'{mm.hill_exponent_median.median():.3f} | {ll.hill_exponent_median.median():.3f} |')
    out.append('')

    # Part B
    lb = td[(td.block == 'lookback') & (td.cost_type == 'power_law')]
    mn = td[(td.block == 'main') & (td.cost_type == 'power_law') & td.alpha.isin([0.1, 0.3])]
    out += ['## Part B: lookback block for normal shocks', '',
            'K by window length l, block `lookback` (normal: C44, pilot D ids 2145–2194*; Laplace and t₃: inherited). '
            'Last row of each α: the main block (l = 50, its own cell and seeds), for reference.', '']
    for a in (0.1, 0.3):
        out += [f'**α = {a}**', '', '| l | normal* | Laplace | t₃ |', '|---|---|---|---|']
        for lk in pdd.LOOKBACK_NORMAL:
            vals = []
            for fam in FAMILIES:
                x = lb[(lb.log_family == fam) & (lb.alpha == a) & (lb.lookback == lk)]
                assert len(x) == 5, (fam, a, lk, len(x))
                vals.append(f'{x.K_mean.median():.2f}')
            out.append(f'| {lk} | ' + ' | '.join(vals) + ' |')
        out.append('| main, l = 50 | ' + ' | '.join(
            f"{mn[(mn.log_family == fam) & (mn.alpha == a)].K_mean.median():.2f}" for fam in FAMILIES) + ' |')
        out.append('')
    out += ['Hill exponent by l (same cells):', '', '| α | l | normal* | Laplace | t₃ |', '|---|---|---|---|---|']
    for a in (0.1, 0.3):
        for lk in pdd.LOOKBACK_NORMAL:
            out.append(f'| {a} | {lk} | ' + ' | '.join(
                f"{lb[(lb.log_family == fam) & (lb.alpha == a) & (lb.lookback == lk)].hill_exponent_median.median():.3f}"
                for fam in FAMILIES) + ' |')
    out.append('')

    # Part C
    p = pd.read_csv(os.path.join(D, 'status_panel_summary.csv')).groupby(['family', 'alpha']).mean(numeric_only=True)
    dec = pd.read_csv(os.path.join(D, 'status_panel_decomposition.csv')).groupby(['family', 'alpha']).mean(numeric_only=True)
    bs = pd.read_csv(os.path.join(D, 'burstiness_summary.csv')).groupby(['family', 'alpha']).mean(numeric_only=True)
    cells = pd.read_csv(os.path.join(D, 'c44_panel_cells.csv')).groupby(['family', 'alpha']).mean(numeric_only=True)
    out += ['## Part C: traced runs at α = 0.5, 0.7, 0.9', '',
            'Owner-return gap (member − standalone within market × size decile, pp per period; Table 4), ordinary-'
            'period share, hazard ratio (standalone / member floor rate), index of dispersion of floor hits (median '
            'over markets; Figure 7 / Table A15) and its binomial reference. Means over reps 0–2. Standalone '
            'firm-periods per (market × decile) cell: median over the 500 cells; "cells used" = cells holding both '
            'statuses (cells without a standalone are left empty, not pooled across deciles); "member weight in '
            'used cells" = share of member firm-periods that the gap uses. Cell counts for α = 0.3 from the C37 '
            'traces, same code.', '',
            '| family | α | gap mean | gap median | ordinary share | hazard ratio | floor m / s | D median | D binomial '
            '| standalone share of firm-periods | standalone fp per cell (median) | cells used / 500 | '
            'member weight in used cells |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for fam in FAMILIES:
        for a in (0.3, 0.5, 0.7, 0.9):
            r, s, b = p.loc[(fam, a)], dec.loc[(fam, a)], bs.loc[(fam, a)]
            star = '*' if a > 0.3 else ''
            cl = cells.loc[(fam, a)] if (fam, a) in cells.index else None
            cc = (f'{cl.standalone_per_cell_median:.0f} | {cl.n_cells_both:.1f} | {cl.member_fp_in_used_cells:.4f}'
                  if cl is not None else '– | – | –')
            out.append(f'| {FAMTXT[fam]} | {a}{star} | {100 * r.diff_fe_mean:.3f} | {100 * r.diff_fe_median:.3f} | '
                       f'{s.share_ordinary:.2f} | {r.floor_rate_standalone / r.floor_rate_member:.1f} | '
                       f'{r.floor_rate_member:.4f} / {r.floor_rate_standalone:.4f} | {b.D_median:.3f} | '
                       f'{b.D_binomial:.3f} | {r.n_standalone / (r.n_member + r.n_standalone):.4f} | {cc} |')
    out.append('')
    if len(cells):
        c9 = pd.read_csv(os.path.join(D, 'c44_panel_cells.csv'))
        out += ['Standalone firm-periods per cell by size decile (median over markets; mean over reps), and cells '
                'without a standalone (of 50 markets):', '',
                '| family | α | ' + ' | '.join(f'D{d}' for d in range(1, 11)) + ' | cells without standalone, D1 … D10 |',
                '|---|---|' + '---|' * 11]
        g = c9.groupby(['family', 'alpha']).mean(numeric_only=True)
        for (fam, a), r in g.iterrows():
            out.append(f'| {FAMTXT[fam]} | {a} | ' + ' | '.join(f"{r[f'standalone_per_cell_median_dec{d}']:.0f}"
                                                               for d in range(1, 11)) +
                       ' | ' + ' '.join(f"{r[f'cells_no_standalone_dec{d}']:.1f}" for d in range(1, 11)) + ' |')
        out.append('')

    # identity
    out += ['## Identity counts', '']
    for f, label in (('identity_c44_design_d.csv', 'pilot D scenarios.json, existing scenarios byte-identical'),
                     ('identity_c44_design_c.csv', 'pilot C scenarios.json, existing scenarios byte-identical'),
                     ('identity_c44_lookback.csv', 'pilot D Laplace/t₃ lookback pickles re-summarised, tidy rows '
                                                   'byte-identical')):
        x = pd.read_csv(os.path.join(ROOT, 'diagnostics', f))
        out.append(f'- {label}: {int(x.identical.sum()):,}/{len(x):,} (`diagnostics/{f}`)')
    extra = os.path.join(ROOT, 'diagnostics', 'identity_c44_appends.md')
    if os.path.exists(extra):
        out += [line.rstrip('\n') for line in open(extra)]
    out.append('')
    with open(os.path.join(D, 'c44_report.md'), 'w') as f:
        f.write('\n'.join(out))
    print('\n'.join(out))


if __name__ == '__main__':
    a = sys.argv
    if '--design-identity' in a:
        sys.exit(0 if design_identity(a[2], a[3], a[4], a[5]) else 1)
    elif '--resummary-lookback' in a:
        sys.exit(0 if resummary_lookback(a[2], a[3]) else 1)
    elif '--append-tidy-c' in a:
        append_tidy(C, a[2], IDS_C, pdd.TOTAL_C, check_c)
    elif '--append-tidy-d' in a:
        append_tidy(D, a[2], IDS_D, pdd.TOTAL_C43, check_d)
    elif '--panel-cells' in a:
        from run_traces import pop_alphas
        alphas = pop_alphas()
        panel_cells(a[2], int(a[a.index('--index') + 1]), alphas)
    elif '--merge-cells' in a:
        merge_cells([float(x) for x in a[2].split(',')])
    elif '--report' in a:
        report()
    else:
        sys.exit(__doc__)
