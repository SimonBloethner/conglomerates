"""C37: pilot D design (pilot_design_d.py, pilot_d/scenarios.json), the moment rule as the base case.

1,995 scenarios: the 1,845 moment twins of pilot C's loggain runs outside rule-replay and the C36 moment block
(255 of them reuse a C36 run), the homogeneous block (120, both rules) and the nu block (30).
C38 appends the alpha-0.9 block (15, ids 1995-2009): 2,010 scenarios, the first 1,995 unchanged.
C39 appends the cv block (45, ids 2010-2054): 2,055 scenarios, the first 2,010 unchanged.
C42 appends the accept block (45, ids 2055-2099): 2,100 scenarios, the first 2,055 unchanged.
C43 appends the alpha-gap block (45, ids 2100-2144): 2,145 scenarios, the first 2,100 unchanged.
C44 appends the normal lookback cells (50, ids 2145-2194, block 'lookback'): 2,195 scenarios, the first 2,145
unchanged; and pilot_c/scenarios.json gains the 60 loggain twins of alpha-gap and alpha-0.9 (ids 2145-2204)."""
import gzip
import json
import os
import pickle
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis'))
sys.path.insert(0, os.path.join(ROOT, 'analytics'))

import pilot_design as pc  # noqa: E402
import pilot_design_d as pdd  # noqa: E402
from pilot_d import model_keys_match  # noqa: E402
from pilots import pop_pilot, pilot_dir  # noqa: E402

TOTAL_C37 = 1995
BLOCK_COUNTS_C37 = {'main': 540, 'equal-split': 180, 'cost-level': 360, 'lookback': 100, 'correlation': 45,
                    'endogenous-alpha': 60, 'floor-level': 90, 'search': 120, 'size': 80, 'cost-level-full': 180,
                    'cost-level-high': 90, 'homogeneous': 120, 'nu': 30}
BLOCK_COUNTS = dict(BLOCK_COUNTS_C37, **{'alpha-0.9': 15, 'cv': 45, 'accept': 45,        # C38, C39, C42
                                         'alpha-gap': 45, 'lookback': 150})               # C43, C44 (+50 normal)
TOTAL_C38 = TOTAL_C37 + 15
TOTAL_C39 = TOTAL_C38 + 45
TOTAL_C42 = TOTAL_C39 + 45
TOTAL_C43 = TOTAL_C42 + 45
TOTAL = TOTAL_C43 + 50
NEW_BLOCKS = ('homogeneous', 'nu', 'alpha-0.9', 'cv', 'accept', 'alpha-gap')   # not inherited from pilot C
D_KEYS = {'pilot', 'twin_id', 'source_id', 'nu'}


@pytest.fixture(scope='module')
def d():
    return pdd.generate_all_scenarios()


@pytest.fixture(scope='module')
def c():
    return {s['scenario_id']: s for s in pc.generate_all_scenarios()}


def test_counts(d):
    assert len(d) == TOTAL == sum(BLOCK_COUNTS.values())
    counts = {}
    for s in d:
        counts[s['block']] = counts.get(s['block'], 0) + 1
    assert counts == BLOCK_COUNTS
    assert [s['scenario_id'] for s in d] == list(range(TOTAL))
    assert sum(s['source_id'] is not None for s in d) == 255
    assert TOTAL_C37 - 255 == 1740                                # new runs in C37 (C38 adds 15)
    assert all(s['pilot'] == 'd' for s in d)


def test_json_matches_generator(d):
    with open(os.path.join(ROOT, 'pilot_d', 'scenarios.json')) as f:
        assert json.load(f) == d


def test_c38_alpha_09_block(d):
    """C38: 15 copies of the main power-law alpha = 0.5 scenarios (same seed, cell, parameters) at alpha = 0.9,
    appended after the C37 scenarios, which are unchanged."""
    f = d[TOTAL_C37:TOTAL_C38]
    assert [s['block'] for s in f] == ['alpha-0.9'] * 15 and [s['scenario_id'] for s in f] == list(range(1995, 2010))
    for s in f:
        src = [t for t in d[:TOTAL_C37] if t['block'] == 'main' and t['cost_type'] == 'power_law'
               and t['log_family'] == s['log_family'] and t['alpha'] == 0.5 and t['rep'] == s['rep']]
        assert len(src) == 1
        t = src[0]
        assert s['alpha'] == 0.9 and s['decision_rule'] == 'moment' and s['twin_id'] is None and s['source_id'] is None
        assert s['seed'] == pc.cell_seed(t['cell_id'], s['rep']) == t['seed']
        assert set(s) == set(t)
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'block', 'alpha', 'twin_id', 'source_id'))


def test_inherited_runs_are_moment_twins_of_pilot_c(d, c):
    """Every inherited scenario equals its pilot C loggain twin except decision_rule, the id and the pilot D keys:
    same cell id, seed, rep and parameters, so both rules run on the same random numbers."""
    inherited = [s for s in d[:TOTAL_C37] if s['block'] not in NEW_BLOCKS]   # C44's normal lookback cells are new
    assert len(inherited) == 1845
    twins = [s['twin_id'] for s in inherited]
    assert len(set(twins)) == len(twins)
    for s in inherited:
        t = c[s['twin_id']]
        assert t['decision_rule'] == 'loggain' and s['decision_rule'] == 'moment'
        assert t['block'] not in ('rule-replay', 'moment')
        assert set(s) - D_KEYS == set(t), s['scenario_id']
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'decision_rule')), s['scenario_id']
        assert s['nu'] == (3.0 if s['log_family'] == 't3' else None)
    # every loggain run of pilot C outside the two dropped blocks has exactly one twin
    assert sorted(twins) == sorted(i for i, t in c.items() if t['block'] not in ('rule-replay', 'moment'))


def test_reused_c36_runs(d, c):
    """The 255 reused runs are exactly the C36 moment block, each the same model run as its pilot D scenario."""
    reused = [s for s in d if s['source_id'] is not None]
    assert sorted(s['source_id'] for s in reused) == sorted(i for i, t in c.items() if t['block'] == 'moment')
    for s in reused:
        assert model_keys_match(c[s['source_id']], s), s['scenario_id']
    by = {}
    for s in reused:
        by[s['block']] = by.get(s['block'], 0) + 1
    assert by == {'main': 135, 'cost-level-high': 60, 'search': 45, 'endogenous-alpha': 15}


def test_model_keys_match_rejects_a_changed_parameter(d, c):
    s = next(x for x in d if x['source_id'] is not None)
    bad = dict(s, alpha=s['alpha'] + 0.1)
    assert not model_keys_match(c[s['source_id']], bad)
    assert not model_keys_match(c[s['source_id']], dict(s, nu=2.5))


def test_no_replay_and_rule_by_block(d):
    assert not any(s['decision_rule'] == 'replay' for s in d)
    for s in d:
        if s['block'] in ('cv', 'accept'):
            assert s['decision_rule'] == s['block']
        elif s['block'] != 'homogeneous':
            assert s['decision_rule'] == 'moment'
    assert sum(s['decision_rule'] == 'loggain' for s in d) == 60
    # moment: 1,845 inherited + 60 homogeneous + 30 nu + 15 alpha-0.9 + 45 alpha-gap + 50 normal lookback (C44)
    assert sum(s['decision_rule'] == 'moment' for s in d) == 2045 == TOTAL - 60 - 45 - 45


def test_homogeneous_block(d, c):
    h = [s for s in d if s['block'] == 'homogeneous']
    assert len(h) == 120
    assert all(s['sigma_range'] == [0.2, 0.2] and s['cost_type'] == 'power_law' and s['twin_id'] is None for s in h)
    assert sorted({s['alpha'] for s in h}) == [0.05, 0.1, 0.3, 0.5]
    keys = {}
    for s in h:
        main = [t for t in c.values() if t['block'] == 'main' and t['cost_type'] == 'power_law'
                and t['log_family'] == s['log_family'] and t['alpha'] == s['alpha'] and t['rep'] == s['rep']]
        assert len(main) == 1 and s['seed'] == main[0]['seed'] and s['cell_id'] == main[0]['cell_id']
        keys.setdefault((s['log_family'], s['alpha'], s['rep']), set()).add(s['decision_rule'])
        # identical to the main power-law cell except the IQR range, the rule and the block
        assert all(s[k] == main[0][k] for k in main[0]
                   if k not in ('scenario_id', 'block', 'sigma_range', 'decision_rule'))
    assert len(keys) == 60 and all(v == {'moment', 'loggain'} for v in keys.values())


def test_nu_block(d, c):
    n = [s for s in d if s['block'] == 'nu']
    assert len(n) == 30
    assert sorted({s['nu'] for s in n}) == [2.5, 4.0]
    assert sorted({s['alpha'] for s in n}) == [0.1, 0.3, 0.5]
    t3 = {(t['alpha'], t['rep']): t for t in c.values()
          if t['block'] == 'main' and t['cost_type'] == 'power_law' and t['log_family'] == 't3'}
    for s in n:
        assert s['log_family'] == 'student_t' and s['sigma_range'] == [0.1, 0.3]
        assert s['seed'] == t3[(s['alpha'], s['rep'])]['seed']


def test_traced_selection(d):
    """analysis/run_traces.select picks the 27 traced cells from pilot D, all under the moment rule."""
    from run_traces import select
    chosen = select(d)
    assert len(chosen) == 27 and all(s['decision_rule'] == 'moment' and s['source_id'] is not None for s in chosen)
    # C44: alpha 0.5 (main), 0.7 (alpha-gap), 0.9 (alpha-0.9), reps 0-2
    c44 = select(d, [0.5, 0.7, 0.9])
    assert len(c44) == 27 and all(s['decision_rule'] == 'moment' for s in c44)
    assert {(s['alpha'], s['block']) for s in c44} == {(0.5, 'main'), (0.7, 'alpha-gap'), (0.9, 'alpha-0.9')}
    assert {s['rep'] for s in c44} == {0, 1, 2}


def test_pilot_c_design_unchanged():
    """C44: pilot_c/scenarios.json = pilot C's 2,145 scenarios (unchanged) + the 60 loggain twins; C44b: + 50."""
    with open(os.path.join(ROOT, 'pilot_c', 'scenarios.json')) as f:
        stored = json.load(f)
    assert stored == pdd.generate_pilot_c_scenarios()
    assert stored[:2145] == pc.generate_all_scenarios()


def test_pop_pilot():
    argv = ['x', '3', '--pilot', 'd', '--out', 'y']
    assert pop_pilot(argv) == 'd' and argv == ['x', '3', '--out', 'y']
    assert pop_pilot(['x']) == 'c'
    with pytest.raises(SystemExit):
        pop_pilot(['x', '--pilot', 'e'])
    assert pilot_dir('d', 'results') == os.path.join('pilot_d', 'results')


def test_runner_passes_nu():
    import run_pilot_c
    src = open(run_pilot_c.__file__).read()
    assert "nu=scenario.get('nu') or 3.0" in src


def test_c39_cv_block(d, c):
    """C39: 45 copies of the main power-law scenarios at alpha 0.1, 0.3, 0.5 (same seed, cell, parameters, loggain
    twin) under decision_rule='cv', appended after the C38 scenarios, which are unchanged."""
    f = d[TOTAL_C38:TOTAL_C39]
    assert [s['block'] for s in f] == ['cv'] * 45 and [s['scenario_id'] for s in f] == list(range(2010, 2055))
    assert sorted({s['alpha'] for s in f}) == [0.1, 0.3, 0.5]
    for s in f:
        src = [t for t in d[:TOTAL_C37] if t['block'] == 'main' and t['cost_type'] == 'power_law'
               and t['log_family'] == s['log_family'] and t['alpha'] == s['alpha'] and t['rep'] == s['rep']]
        assert len(src) == 1
        t = src[0]
        assert s['decision_rule'] == 'cv' and s['source_id'] is None and s['twin_id'] == t['twin_id']
        assert c[s['twin_id']]['decision_rule'] == 'loggain' and s['seed'] == t['seed'] == c[s['twin_id']]['seed']
        assert set(s) == set(t)
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'block', 'decision_rule', 'source_id'))


def test_c42_accept_block(d, c):
    """C42: 45 copies of the main power-law scenarios at alpha 0.1, 0.3, 0.5 (same seed, cell, parameters, loggain
    twin) under decision_rule='accept', appended after the C39 scenarios, which are unchanged."""
    f = d[TOTAL_C39:TOTAL_C42]
    assert [s['block'] for s in f] == ['accept'] * 45 and [s['scenario_id'] for s in f] == list(range(2055, 2100))
    assert sorted({s['alpha'] for s in f}) == [0.1, 0.3, 0.5]
    cv = d[TOTAL_C38:TOTAL_C39]
    for s, v in zip(f, cv):
        assert all(s[k] == v[k] for k in s if k not in ('scenario_id', 'block', 'decision_rule'))
        assert s['decision_rule'] == 'accept' and s['source_id'] is None
        assert c[s['twin_id']]['decision_rule'] == 'loggain' and s['seed'] == c[s['twin_id']]['seed']


def test_c43_alpha_gap_block(d):
    """C43: 45 copies of the main power-law alpha = 0.5 scenarios (same seed, cell, parameters) at alpha 0.6, 0.7,
    0.8, appended after the C42 scenarios, which are unchanged; built as the C38 alpha-0.9 block."""
    f = d[TOTAL_C42:TOTAL_C43]
    assert [s['block'] for s in f] == ['alpha-gap'] * 45 and [s['scenario_id'] for s in f] == list(range(2100, 2145))
    assert [(s['log_family'], s['alpha'], s['rep']) for s in f] == [
        (fam, a, r) for fam in pc.FAMILIES for a in (0.6, 0.7, 0.8) for r in range(pc.N_REPS)]
    nine = {(s['log_family'], s['rep']): s for s in d[TOTAL_C37:TOTAL_C38]}
    for s in f:
        src = [t for t in d[:TOTAL_C37] if t['block'] == 'main' and t['cost_type'] == 'power_law'
               and t['log_family'] == s['log_family'] and t['alpha'] == 0.5 and t['rep'] == s['rep']]
        assert len(src) == 1
        t = src[0]
        assert s['decision_rule'] == 'moment' and s['twin_id'] is None and s['source_id'] is None
        assert s['seed'] == pc.cell_seed(t['cell_id'], s['rep']) == t['seed']
        assert set(s) == set(t)
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'block', 'alpha', 'twin_id', 'source_id'))
        # the same scenario as the alpha-0.9 copy of its family and rep, up to alpha
        n = nine[(s['log_family'], s['rep'])]
        assert all(s[k] == n[k] for k in s if k not in ('scenario_id', 'block', 'alpha'))


def test_c44_lookback_normal(d, c):
    """C44: the normal lookback cells, built by pilot_design.generate_lookback_block with families ['normal'] and l up
    to 500, as pilot D scenarios (moment rule, no twin); they mirror the inherited Laplace cells one for one."""
    f = d[TOTAL_C43:]
    assert [s['scenario_id'] for s in f] == list(range(2145, 2195)) and {s['block'] for s in f} == {'lookback'}
    assert [(s['lookback'], s['alpha'], s['rep']) for s in f] == [
        (lk, a, r) for lk in (20, 50, 100, 200, 500) for a in (0.1, 0.3) for r in range(pc.N_REPS)]
    assert sorted({s['cell_id'] for s in f}) == [64, 65, 66, 67, 68]
    assert max(t['cell_id'] for t in c.values()) == 63
    lap = {(s['lookback'], s['alpha'], s['rep']): s for s in d[:TOTAL_C37]
           if s['block'] == 'lookback' and s['log_family'] == 'laplace'}
    assert len(lap) == 50
    for s in f:
        assert s['log_family'] == 'normal' and s['decision_rule'] == 'moment' and s['pilot'] == 'd'
        assert s['twin_id'] is None and s['source_id'] is None and s['nu'] is None
        assert s['seed'] == pc.cell_seed(s['cell_id'], s['rep'])
        t = lap[(s['lookback'], s['alpha'], s['rep'])]
        assert list(s) == list(t)                                      # same keys in the same order
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'cell_id', 'seed', 'log_family', 'twin_id', 'nu'))
    # seeds within a cell are shared across alpha and differ across cells and from every pilot C seed
    seeds = {s['seed'] for s in f}
    assert len(seeds) == 25 and not seeds & {t['seed'] for t in c.values()}


def test_c44_loggain_twins(d):
    """C44: pilot C's loggain twins of the alpha-gap and alpha-0.9 scenarios (ids 2145-2204)."""
    tw, sid = pdd.generate_loggain_twins(d)
    assert sid == 2205 and [s['scenario_id'] for s in tw] == list(range(2145, 2205))
    assert [(s['log_family'], s['alpha'], s['rep']) for s in tw] == [
        (fam, a, r) for fam in pc.FAMILIES for a in (0.6, 0.7, 0.8, 0.9) for r in range(pc.N_REPS)]
    for s in tw:
        t = d[s['twin_id']]
        assert t['block'] == s['block'] in ('alpha-gap', 'alpha-0.9') and t['decision_rule'] == 'moment'
        assert s['decision_rule'] == 'loggain' and s['pilot'] == 'c'
        assert list(s) == list(t)
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'decision_rule', 'pilot', 'twin_id'))


def test_c44b_lookback_twins(d):
    """C44b: pilot C's loggain twins of the normal lookback scenarios (pilot C ids 2205-2254, twins of D 2145-2194)."""
    tw, sid = pdd.generate_lookback_twins(d)
    assert sid == 2255 and [s['scenario_id'] for s in tw] == list(range(2205, 2255))
    assert [s['twin_id'] for s in tw] == list(range(2145, 2195))
    assert [(s['lookback'], s['alpha'], s['rep']) for s in tw] == [
        (l, a, r) for l in (20, 50, 100, 200, 500) for a in (0.1, 0.3) for r in range(pc.N_REPS)]
    for s in tw:
        t = d[s['twin_id']]
        assert t['block'] == s['block'] == 'lookback' and t['decision_rule'] == 'moment' and t['log_family'] == 'normal'
        assert s['decision_rule'] == 'loggain' and s['pilot'] == 'c'
        assert list(s) == list(t)
        assert all(s[k] == t[k] for k in t if k not in ('scenario_id', 'decision_rule', 'pilot', 'twin_id'))
    assert pdd.generate_pilot_c_scenarios()[2205:] == tw
