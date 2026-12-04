#!/usr/bin/env python3
"""
C44b: the loggain twins of pilot D's 50 normal lookback scenarios (pilot C ids 2205-2254).

    python analytics/c44b.py --design-identity <stored pilot_c json> <out csv>
    python analytics/c44b.py --append-tidy <results dir>     # 50 rows -> pilot_c/tidy.csv
    python analytics/c44b.py --report [<walltime text>]      # -> pilot_d/c44b_report.md

--design-identity: every one of the 2,205 scenarios of the stored pilot_c/scenarios.json (before C44b) is
  byte-identical to the same scenario of the regenerated file, and the stored text up to its last scenario is a
  prefix of the new text (analytics/c44.py _identity).
--append-tidy: the new tidy rows (summarize_pilot_c.create_tidy_df) appended to pilot_c/tidy.csv; written only if
  the existing text is kept byte for byte (analytics/c44.py append_tidy).
--report: K by l for the normal lookback cells under both rules beside the Laplace and t3 cells. No reading.
"""
import csv
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'analytics'))
import c44  # noqa: E402
from c44 import C, D, FAMTXT, pdd  # noqa: E402

IDS = range(pdd.TOTAL_C_C44, pdd.TOTAL_C_C44B)   # 2205-2254
FAMILIES = ('normal', 'laplace', 't3')
IDENTITY = os.path.join(ROOT, 'diagnostics', 'identity_c44b_design_c.csv')


def design_identity(stored_c, out_csv):
    rows, prefix_ok = c44._identity(stored_c, os.path.join(C, 'scenarios.json'), pdd.TOTAL_C_C44, pdd.TOTAL_C_C44B)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_id = sum(r['identical'] for r in rows)
    print(f'pilot C: {n_id:,}/{len(rows):,} existing scenarios byte-identical; text prefix identical: {prefix_ok}')
    return n_id == len(rows) and prefix_ok


def check(new):
    assert (new.decision_rule == 'loggain').all() and (new.block == 'lookback').all()
    assert (new.log_family == 'normal').all() and sorted(new.lookback.unique()) == pdd.LOOKBACK_NORMAL
    # tidy.csv has no twin_id: the twin of pilot C id 2205 + k is pilot D id 2145 + k (generate_lookback_twins)
    d = pd.read_csv(os.path.join(D, 'tidy.csv')).set_index('scenario_id')
    for _, r in new.iterrows():
        x = d.loc[int(r.scenario_id) - pdd.TOTAL_C_C44 + pdd.TOTAL_C43]
        assert (x.block, x.log_family, x.lookback, x.alpha, x.rep, x.seed, x.cell_id, x.decision_rule) == \
            (r.block, r.log_family, r.lookback, r.alpha, r.rep, r.seed, r.cell_id, 'moment'), r.scenario_id


def report(walltime=None):
    c = pd.read_csv(os.path.join(C, 'tidy.csv'))
    d = pd.read_csv(os.path.join(D, 'tidy.csv'))
    lb = pd.concat([c[(c.block == 'lookback') & (c.decision_rule == 'loggain')],
                    d[(d.block == 'lookback') & (d.decision_rule == 'moment')]])
    g = lb.groupby(['alpha', 'lookback', 'log_family', 'decision_rule']).K_mean.agg(['median', 'size'])
    assert (g['size'] == 5).all() and len(g) == 2 * 5 * 3 * 2, g
    cols = [(f, r) for f in FAMILIES for r in ('moment', 'loggain')]
    out = ['# C44b: loggain twin of the normal lookback cells', '',
           'Mean members per conglomerate K by window length l, lookback block (power law), median over 5 reps. '
           'Moment rule from `pilot_d/tidy.csv`, loggain rule from `pilot_c/tidy.csv`. '
           'Normal loggain cells are the 50 C44b runs (pilot C ids 2205–2254, twins of pilot D 2145–2194, '
           'same cells 64–68 and seeds); the Laplace and t₃ cells are the existing ones.', '']
    for alpha in sorted(lb.alpha.unique()):
        out += [f'## α = {alpha:g}', '',
                '| l | ' + ' | '.join(f'{FAMTXT[f]} {r}' for f, r in cols) + ' |',
                '|---' * (len(cols) + 1) + '|']
        for l in pdd.LOOKBACK_NORMAL:
            out.append(f'| {l} | ' + ' | '.join(f"{g.loc[(alpha, l, f, r), 'median']:.3f}" for f, r in cols) + ' |')
        out.append('')
    ident = pd.read_csv(IDENTITY)
    new = c[c.scenario_id.isin(IDS)]
    out += ['## Identity counts', '',
            f'- pilot C scenarios.json, existing scenarios byte-identical: {int(ident.identical.sum()):,}/{len(ident):,} '
            '(`diagnostics/identity_c44b_design_c.csv`)',
            f'- `pilot_c/tidy.csv`: {pdd.TOTAL_C_C44:,} existing rows identical (prefix check against the copy taken '
            f'before C44b), {len(new)} appended']
    if walltime:
        out += ['', '## Walltime', '', walltime]
    text = '\n'.join(out) + '\n'
    with open(os.path.join(D, 'c44b_report.md'), 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    a = sys.argv
    if '--design-identity' in a:
        sys.exit(0 if design_identity(a[2], a[3]) else 1)
    elif '--append-tidy' in a:
        c44.append_tidy(C, a[2], IDS, pdd.TOTAL_C_C44, check)
    elif '--report' in a:
        report(a[2] if len(a) > 2 else None)
    else:
        sys.exit(__doc__)
