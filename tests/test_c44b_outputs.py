"""C44b: the 50 loggain twins of the normal lookback cells in pilot_c/tidy.csv and the identity check."""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C, D = os.path.join(ROOT, 'pilot_c'), os.path.join(ROOT, 'pilot_d')


def test_lookback_twin_rows():
    c = pd.read_csv(os.path.join(C, 'tidy.csv'))
    d = pd.read_csv(os.path.join(D, 'tidy.csv')).set_index('scenario_id')
    t = c[c.scenario_id >= 2205]
    assert len(t) == 50 and list(t.scenario_id) == list(range(2205, 2255))
    assert (t.decision_rule == 'loggain').all() and (t.block == 'lookback').all() and (t.log_family == 'normal').all()
    for _, r in t.iterrows():
        x = d.loc[int(r.scenario_id) - 60]   # twin of pilot C 2205 + k is pilot D 2145 + k
        assert (r.seed, r.cell_id, r.lookback, r.alpha, r.rep) == (x.seed, x.cell_id, x.lookback, x.alpha, x.rep)
    lb = c[(c.block == 'lookback')]
    assert lb.groupby(['log_family', 'lookback', 'alpha']).size().eq(5).all() and len(lb) == 150


def test_identity_check():
    x = pd.read_csv(os.path.join(ROOT, 'diagnostics', 'identity_c44b_design_c.csv'))
    assert len(x) == 2205 and x.identical.all()
