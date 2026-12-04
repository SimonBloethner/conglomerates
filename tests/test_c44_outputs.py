"""C44: the outputs of the three parts (loggain twins at alpha 0.6-0.9 in pilot_c/tidy.csv, the normal lookback cells
in pilot_d/tidy.csv, the 27 traced runs at alpha 0.5, 0.7, 0.9 appended to the trace summaries) and the identity
checks (diagnostics/identity_c44_*)."""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C, D = os.path.join(ROOT, 'pilot_c'), os.path.join(ROOT, 'pilot_d')
NEW_ALPHAS = [0.5, 0.7, 0.9]


def test_loggain_twin_rows():
    c = pd.read_csv(os.path.join(C, 'tidy.csv'))
    d = pd.read_csv(os.path.join(D, 'tidy.csv')).set_index('scenario_id')
    t = c[c.scenario_id.between(2145, 2204)]  # C44b appends 2205-2254
    assert len(t) == 60 and list(t.scenario_id) == list(range(2145, 2205))
    assert (t.decision_rule == 'loggain').all() and set(t.block) == {'alpha-gap', 'alpha-0.9'}
    assert t.groupby(['log_family', 'alpha']).size().eq(5).all() and sorted(t.alpha.unique()) == [0.6, 0.7, 0.8, 0.9]
    # same cell and seed as the moment scenario of the same block, family, alpha and rep
    m = d[d.block.isin(['alpha-gap', 'alpha-0.9'])].reset_index().set_index(['log_family', 'alpha', 'rep'])
    for _, r in t.iterrows():
        x = m.loc[(r.log_family, r.alpha, r.rep)]
        assert r.seed == x.seed and r.cell_id == x.cell_id and r.block == x.block


def test_lookback_normal_rows():
    d = pd.read_csv(os.path.join(D, 'tidy.csv'))
    n = d[d.scenario_id >= 2145]
    assert len(n) == 50 and list(n.scenario_id) == list(range(2145, 2195))
    assert (n.block == 'lookback').all() and (n.log_family == 'normal').all() and (n.decision_rule == 'moment').all()
    assert n.twin_id.isna().all() and n.source_id.isna().all()
    lb = d[d.block == 'lookback']
    assert lb.groupby(['log_family', 'lookback', 'alpha']).size().eq(5).all() and len(lb) == 150


def test_trace_summaries_appended():
    for name, per_trace in (('status_panel_summary.csv', 1), ('status_panel_decomposition.csv', 1),
                            ('event_study_summary.csv', 1), ('burstiness_summary.csv', 1),
                            ('event_study_matching_by_rep.csv', 6)):
        df = pd.read_csv(os.path.join(D, name))
        new = df[df.alpha.isin(NEW_ALPHAS)]
        assert len(new) == 27 * per_trace, name
        assert new.groupby(['family', 'alpha']).rep.nunique().eq(3).all(), name
    dec = pd.read_csv(os.path.join(D, 'status_panel_decomposition.csv'))
    assert dec.check_floor_jump_aligned.all() and dec.check_floor_matches_pickle.all()
    m = pd.read_csv(os.path.join(D, 'event_study_matching.csv'))
    assert len(m[m.alpha.isin(NEW_ALPHAS)]) == 9 * 6
    for name in ('growth_distributions.csv', 'growth_distributions_exclusions.csv', 'rank_mobility.csv',
                 'rank_range_sd.csv'):
        df = pd.read_csv(os.path.join(D, name))
        assert sorted(df[df.alpha >= 0.5].alpha.unique()) == NEW_ALPHAS, name
    cells = pd.read_csv(os.path.join(D, 'c44_panel_cells.csv'))
    assert len(cells) == 36 and sorted(cells.alpha.unique()) == [0.3] + NEW_ALPHAS


def test_identity_checks():
    for f, n in (('identity_c44_design_d.csv', 2145), ('identity_c44_design_c.csv', 2145),
                 ('identity_c44_lookback.csv', 100)):
        x = pd.read_csv(os.path.join(ROOT, 'diagnostics', f))
        assert len(x) == n and x.identical.all(), f
    text = open(os.path.join(ROOT, 'diagnostics', 'identity_c44_appends.md')).read()
    assert 'CHANGED' not in text and text.count('identical') == 12
