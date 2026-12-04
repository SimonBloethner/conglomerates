#!/usr/bin/env python3
"""
Phase C pilot design generator.

Generates pilot_c/scenarios.json with factorial design for Phase C experiments.

Fixed parameters:
- M=N=50, merge_thresh=0.05, proportional=False
- growth_process=log_family, mu_range=(0.01, 0.1), sigma_range=(0.1, 0.3)
- sharing_rule=proportional (default), floor_c=0.12717 from C14 calibration
- decision_rule=loggain (default), g=0.055 (mid-range growth)
- market_size_fixed=True (normalize sizes within each market)
- T=11000, burn_in=8000 from C14
- metric_every=100, 5 reps, common random numbers
- α grid: [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]

Blocks:
- main: 3 families × 4 costs × 9 α × 5 reps = 540 runs
- equal-split: normal × 4 costs × 9 α × 5 reps = 180 runs
- cost level: laplace × 4 costs × 2 multipliers × 9 α × 5 reps = 360 runs
- lookback: (laplace + t3) × power_law × 4 lookbacks × 2 α × 5 reps = 80 runs
- correlation: laplace × power_law × cross_corr=0.3 × 9 α × 5 reps = 45 runs
- endogenous α: 3 families × 4 costs × 5 reps = 60 runs (α_start=0.1)
- rule-replay: laplace × power_law × decision_rule=replay × 9 α × 5 reps = 45 runs
- floor-level: laplace × power_law × 2 floor values × 9 α × 5 reps = 90 runs
- lookback 500: (laplace + t3) × power_law × 2 α × 5 reps = 20 runs (block 'lookback')
- search: 3 families × power_law × merge_thresh {0.2, 1.0} × 4 α × 5 reps = 120 runs
- size: laplace × power_law × (M, N) ∈ {25, 100}² × 4 α × 5 reps = 80 runs (floor_c = c*(N), C32)
- cost level full: laplace × (linear + quadratic) × 2 multipliers × 9 α × 5 reps = 180 runs (C33)
- cost level high: (laplace + t3) × power_law × b0 multipliers {5, 10, 20} × 3 α × 5 reps = 90 runs (C35)
- moment: decision_rule='moment' copies of 255 loggain runs (main power_law 135, cost-level-high ×5/×20 60,
  search p = 1 45, endogenous α power_law 15), same cell ids and seeds as their counterparts (C36)

Total: 2145 runs

C44: pilot_c/scenarios.json appends the loggain twins of pilot D's alpha-gap and alpha-0.9 scenarios (3 families ×
α {0.6, 0.7, 0.8, 0.9} × 5 reps = 60, ids 2145-2204, built in pilot_design_d.generate_loggain_twins); the 2,145
scenarios of generate_all_scenarios() are unchanged.
C44b: then the loggain twins of pilot D's normal lookback cells (l ∈ {20, 50, 100, 200, 500} × α {0.1, 0.3} × 5 reps
= 50, ids 2205-2254, block 'lookback', pilot_design_d.generate_lookback_twins).
"""
import json
import os
from pathlib import Path


# ============================================================================
# FIXED PARAMETERS
# ============================================================================

M = 50
N = 50
SEARCH_PROB = 0.05  # search probability p (scenario key 'merge_thresh')
COST_AS_DRAG = True  # coordination cost charged as a growth drag (scenario key 'proportional' = False)
GROWTH_PROCESS = 'log_family'
MU_RANGE = (0.01, 0.1)
IQR_RANGE = (0.1, 0.3)  # range of the market IQR q_m (scenario key 'sigma_range')
SHARING_RULE = 'proportional'
METRIC_EVERY = 100
N_REPS = 5

# Floor coefficient from C14: calibrated c_star = 0.12717
FLOOR_C = 0.12717

# C32: floor coefficient c*(N) for the size block (analytics/floor_calibration.md, target Hill 1.06)
FLOOR_C_BY_N = {25: 0.06908, 100: 0.15838}

# Alpha grid (9 values)
ALPHA_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]

# Distribution families
FAMILIES = ['normal', 'laplace', 't3']

# Cost types with calibrated defaults (from benchmarks.py)
COST_FORMS = ['linear', 'quadratic', 'exponential', 'power_law']

# Cost parameters (calibrated for convergence at size=40)
COST_PARAMS = {
    'power_law': {'c0': 0.00002032, 'c1': 1.2, 'c2': 0.001},
    'linear': {'c0': 0.00001, 'c1': 0.00004225, 'c2': 0.001},
    'quadratic': {'c0': 0.0001, 'c1': 0.000001, 'c2': 0.00000097},
    'exponential': {'c0': 0.001, 'c1': 0.01326571, 'c2': 0.001},
}

# Base seed for common random numbers
BASE_SEED = 42

# Burn-in parameters (from C14)
T = 11000
BURN_IN = 8000


# ============================================================================
# SCENARIO GENERATION
# ============================================================================

def make_base_params():
    """Return fixed parameters common to all scenarios."""
    return {
        'M': M,
        'N': N,
        'T': T,
        'burn_in': BURN_IN,
        'merge_thresh': SEARCH_PROB,
        'proportional': not COST_AS_DRAG,
        'growth_process': GROWTH_PROCESS,
        'mu_range': list(MU_RANGE),
        'sigma_range': list(IQR_RANGE),
        'floor_c': FLOOR_C,
        'metric_every': METRIC_EVERY,
        'market_size_fixed': True,  # C14: normalize sizes within each market
        'decision_rule': 'loggain',  # C17: loggain decision rule
        'g': 0.055,  # C17: growth rate for demeaning (mid-range of mu_range)
    }


def cell_seed(cell_id, rep):
    """
    Compute seed for (cell, rep).

    Seeds are identical across α within a cell and differ across reps.
    A cell is defined by (block, family, cost_type, lookback, cross_corr, sharing_rule).
    This ensures common random numbers for comparing different α values.
    """
    return BASE_SEED + cell_id * 100 + rep


def generate_main_block(scenarios, scenario_id):
    """
    Main block: 3 families × 4 costs × 9 α × 5 reps = 540 runs
    """
    cell_id = 0
    for family in FAMILIES:
        for cost_form in COST_FORMS:
            # All α values within this (family, cost_type) share seeds per rep
            for alpha in ALPHA_GRID:
                for rep in range(N_REPS):
                    s = make_base_params()
                    s.update({
                        'block': 'main',
                        'scenario_id': scenario_id,
                        'cell_id': cell_id,
                        'log_family': family,
                        'cost_type': cost_form,
                        'c0': COST_PARAMS[cost_form]['c0'],
                        'c1': COST_PARAMS[cost_form]['c1'],
                        'c2': COST_PARAMS[cost_form]['c2'],
                        'lookback': 50,
                        'cross_corr': 0.0,
                        'alpha': alpha,
                        'sharing_rule': SHARING_RULE,
                        'rep': rep,
                        'seed': cell_seed(cell_id, rep),
                        'alpha_endogenous': False,
                    })
                    scenarios.append(s)
                    scenario_id += 1
            cell_id += 1
    return scenario_id, cell_id


def generate_equal_split_block(scenarios, scenario_id, cell_id):
    """
    Equal-split check: normal × 4 costs × 9 α × 5 reps = 180 runs
    sharing_rule=equal
    """
    family = 'normal'
    for cost_form in COST_FORMS:
        # All α values within this (cost_type) share seeds per rep
        for alpha in ALPHA_GRID:
            for rep in range(N_REPS):
                s = make_base_params()
                s.update({
                    'block': 'equal-split',
                    'scenario_id': scenario_id,
                    'cell_id': cell_id,
                    'log_family': family,
                    'cost_type': cost_form,
                    'c0': COST_PARAMS[cost_form]['c0'],
                    'c1': COST_PARAMS[cost_form]['c1'],
                    'c2': COST_PARAMS[cost_form]['c2'],
                    'lookback': 50,
                    'cross_corr': 0.0,
                    'alpha': alpha,
                    'sharing_rule': 'equal',
                    'rep': rep,
                    'seed': cell_seed(cell_id, rep),
                    'alpha_endogenous': False,
                })
                scenarios.append(s)
                scenario_id += 1
        cell_id += 1
    return scenario_id, cell_id


def generate_cost_level_block(scenarios, scenario_id, cell_id):
    """
    Cost level: laplace × 4 costs × 2 multipliers × 9 α × 5 reps = 360 runs
    Multipliers: 0.5 and 2.0 applied to c0
    """
    family = 'laplace'
    multipliers = [0.5, 2.0]

    for cost_form in COST_FORMS:
        for mult in multipliers:
            # All α values within this (cost_type, mult) share seeds per rep
            for alpha in ALPHA_GRID:
                for rep in range(N_REPS):
                    s = make_base_params()
                    s.update({
                        'block': 'cost-level',
                        'scenario_id': scenario_id,
                        'cell_id': cell_id,
                        'log_family': family,
                        'cost_type': cost_form,
                        'c0': COST_PARAMS[cost_form]['c0'] * mult,
                        'c1': COST_PARAMS[cost_form]['c1'],
                        'c2': COST_PARAMS[cost_form]['c2'],
                        'cost_multiplier': mult,
                        'lookback': 50,
                        'cross_corr': 0.0,
                        'alpha': alpha,
                        'sharing_rule': SHARING_RULE,
                        'rep': rep,
                        'seed': cell_seed(cell_id, rep),
                        'alpha_endogenous': False,
                    })
                    scenarios.append(s)
                    scenario_id += 1
            cell_id += 1
    return scenario_id, cell_id


def generate_lookback_block(scenarios, scenario_id, cell_id, families=('laplace', 't3'),
                            lookbacks=(20, 50, 100, 200)):
    """
    Lookback: (laplace + t3) × power_law × 4 lookbacks × 2 α × 5 reps = 80 runs
    Lookbacks: [20, 50, 100, 200] (lookback 500 is generate_lookback500_block)
    α values: [0.1, 0.3]
    C44: families and lookbacks are arguments (defaults: the pilot C block above, unchanged); pilot D's normal
    lookback cells (pilot_design_d.generate_lookback_normal) call it with ['normal'] and l up to 500.
    """
    cost_form = 'power_law'
    alpha_values = [0.1, 0.3]

    for family in families:
        for window in lookbacks:
            # All α values within this (family, lookback) share seeds per rep
            for alpha in alpha_values:
                for rep in range(N_REPS):
                    s = make_base_params()
                    s.update({
                        'block': 'lookback',
                        'scenario_id': scenario_id,
                        'cell_id': cell_id,
                        'log_family': family,
                        'cost_type': cost_form,
                        'c0': COST_PARAMS[cost_form]['c0'],
                        'c1': COST_PARAMS[cost_form]['c1'],
                        'c2': COST_PARAMS[cost_form]['c2'],
                        'lookback': window,
                        'cross_corr': 0.0,
                        'alpha': alpha,
                        'sharing_rule': SHARING_RULE,
                        'rep': rep,
                        'seed': cell_seed(cell_id, rep),
                        'alpha_endogenous': False,
                    })
                    scenarios.append(s)
                    scenario_id += 1
            cell_id += 1
    return scenario_id, cell_id


def generate_correlation_block(scenarios, scenario_id, cell_id):
    """
    Correlation: laplace × power_law × cross_corr=0.3 × 9 α × 5 reps = 45 runs
    """
    family = 'laplace'
    cost_form = 'power_law'

    # All α values share seeds per rep (one cell for this block)
    for alpha in ALPHA_GRID:
        for rep in range(N_REPS):
            s = make_base_params()
            s.update({
                'block': 'correlation',
                'scenario_id': scenario_id,
                'cell_id': cell_id,
                'log_family': family,
                'cost_type': cost_form,
                'c0': COST_PARAMS[cost_form]['c0'],
                'c1': COST_PARAMS[cost_form]['c1'],
                'c2': COST_PARAMS[cost_form]['c2'],
                'lookback': 50,
                'cross_corr': 0.3,
                'alpha': alpha,
                'sharing_rule': SHARING_RULE,
                'rep': rep,
                'seed': cell_seed(cell_id, rep),
                'alpha_endogenous': False,
            })
            scenarios.append(s)
            scenario_id += 1
    cell_id += 1
    return scenario_id, cell_id


def generate_endogenous_alpha_block(scenarios, scenario_id, cell_id):
    """
    Endogenous α: 3 families × 4 costs × 5 reps = 60 runs
    alpha_endogenous=True, start α=0.1
    """
    for family in FAMILIES:
        for cost_form in COST_FORMS:
            # Each (family, cost_type) is a cell
            for rep in range(N_REPS):
                s = make_base_params()
                s.update({
                    'block': 'endogenous-alpha',
                    'scenario_id': scenario_id,
                    'cell_id': cell_id,
                    'log_family': family,
                    'cost_type': cost_form,
                    'c0': COST_PARAMS[cost_form]['c0'],
                    'c1': COST_PARAMS[cost_form]['c1'],
                    'c2': COST_PARAMS[cost_form]['c2'],
                    'lookback': 50,
                    'cross_corr': 0.0,
                    'alpha': 0.1,  # Start alpha
                    'sharing_rule': SHARING_RULE,
                    'rep': rep,
                    'seed': cell_seed(cell_id, rep),
                    'alpha_endogenous': True,
                })
                scenarios.append(s)
                scenario_id += 1
            cell_id += 1
    return scenario_id, cell_id


def generate_rule_replay_block(scenarios, scenario_id, cell_id):
    """
    Rule-replay: laplace × power_law × decision_rule=replay × 9 α × 5 reps = 45 runs
    Compares replay decision rule (Phase B default) to loggain.
    """
    family = 'laplace'
    cost_form = 'power_law'

    # All α values share seeds per rep (one cell for this block)
    for alpha in ALPHA_GRID:
        for rep in range(N_REPS):
            s = make_base_params()
            s['decision_rule'] = 'replay'  # Override loggain default
            del s['g']  # Not needed for replay rule
            s.update({
                'block': 'rule-replay',
                'scenario_id': scenario_id,
                'cell_id': cell_id,
                'log_family': family,
                'cost_type': cost_form,
                'c0': COST_PARAMS[cost_form]['c0'],
                'c1': COST_PARAMS[cost_form]['c1'],
                'c2': COST_PARAMS[cost_form]['c2'],
                'lookback': 50,
                'cross_corr': 0.0,
                'alpha': alpha,
                'sharing_rule': SHARING_RULE,
                'rep': rep,
                'seed': cell_seed(cell_id, rep),
                'alpha_endogenous': False,
            })
            scenarios.append(s)
            scenario_id += 1
    cell_id += 1
    return scenario_id, cell_id


def generate_floor_level_block(scenarios, scenario_id, cell_id):
    """
    Floor-level: laplace × power_law × 2 floor values × 9 α × 5 reps = 90 runs
    Floor values: c ∈ {0.10, 0.35}
    c=0.10 gives Hill ≈ 1.0 (steeper distribution)
    c=0.35 gives Hill ≈ 1.5 (flatter distribution)
    """
    family = 'laplace'
    cost_form = 'power_law'
    floor_values = [0.10, 0.35]

    for floor_c in floor_values:
        # All α values within this (floor_c) share seeds per rep
        for alpha in ALPHA_GRID:
            for rep in range(N_REPS):
                s = make_base_params()
                s['floor_c'] = floor_c  # Override default floor
                s.update({
                    'block': 'floor-level',
                    'scenario_id': scenario_id,
                    'cell_id': cell_id,
                    'log_family': family,
                    'cost_type': cost_form,
                    'c0': COST_PARAMS[cost_form]['c0'],
                    'c1': COST_PARAMS[cost_form]['c1'],
                    'c2': COST_PARAMS[cost_form]['c2'],
                    'lookback': 50,
                    'cross_corr': 0.0,
                    'alpha': alpha,
                    'sharing_rule': SHARING_RULE,
                    'rep': rep,
                    'seed': cell_seed(cell_id, rep),
                    'alpha_endogenous': False,
                })
                scenarios.append(s)
                scenario_id += 1
        cell_id += 1
    return scenario_id, cell_id


def generate_lookback500_block(scenarios, scenario_id, cell_id):
    """
    Lookback 500: (laplace + t3) × power_law × lookback 500 × 2 α × 5 reps = 20 runs
    block = 'lookback'; one cell per family; α values share seeds within a cell.
    """
    families = ['laplace', 't3']
    cost_form = 'power_law'
    window = 500
    alpha_values = [0.1, 0.3]

    for family in families:
        for alpha in alpha_values:
            for rep in range(N_REPS):
                s = make_base_params()
                s.update({
                    'block': 'lookback',
                    'scenario_id': scenario_id,
                    'cell_id': cell_id,
                    'log_family': family,
                    'cost_type': cost_form,
                    'c0': COST_PARAMS[cost_form]['c0'],
                    'c1': COST_PARAMS[cost_form]['c1'],
                    'c2': COST_PARAMS[cost_form]['c2'],
                    'lookback': window,
                    'cross_corr': 0.0,
                    'alpha': alpha,
                    'sharing_rule': SHARING_RULE,
                    'rep': rep,
                    'seed': cell_seed(cell_id, rep),
                    'alpha_endogenous': False,
                })
                scenarios.append(s)
                scenario_id += 1
        cell_id += 1
    return scenario_id, cell_id


def generate_search_block(scenarios, scenario_id, cell_id):
    """
    Search: 3 families × power_law × merge_thresh {0.2, 1.0} × 4 α × 5 reps = 120 runs
    α values: [0.05, 0.1, 0.3, 0.5]; lookback 50, cross_corr 0.0.
    One cell per (family, merge_thresh); α values share seeds within a cell.
    """
    cost_form = 'power_law'
    merge_threshs = [0.2, 1.0]
    alpha_values = [0.05, 0.1, 0.3, 0.5]

    for family in FAMILIES:
        for search_prob in merge_threshs:
            for alpha in alpha_values:
                for rep in range(N_REPS):
                    s = make_base_params()
                    s['merge_thresh'] = search_prob  # Override default search intensity
                    s.update({
                        'block': 'search',
                        'scenario_id': scenario_id,
                        'cell_id': cell_id,
                        'log_family': family,
                        'cost_type': cost_form,
                        'c0': COST_PARAMS[cost_form]['c0'],
                        'c1': COST_PARAMS[cost_form]['c1'],
                        'c2': COST_PARAMS[cost_form]['c2'],
                        'lookback': 50,
                        'cross_corr': 0.0,
                        'alpha': alpha,
                        'sharing_rule': SHARING_RULE,
                        'rep': rep,
                        'seed': cell_seed(cell_id, rep),
                        'alpha_endogenous': False,
                    })
                    scenarios.append(s)
                    scenario_id += 1
            cell_id += 1
    return scenario_id, cell_id


def generate_size_block(scenarios, scenario_id, cell_id):
    """
    Size: laplace × power_law × (M, N) ∈ {(25, 25), (25, 100), (100, 25), (100, 100)} × 4 α × 5 reps = 80 runs
    α values: [0.0, 0.1, 0.3, 0.5]; lookback 50, cross_corr 0.0, merge_thresh 0.05.
    floor_c = c*(N) from the C32 calibration. One cell per (M, N); α values share seeds within a cell.
    """
    family = 'laplace'
    cost_form = 'power_law'
    sizes = [(25, 25), (25, 100), (100, 25), (100, 100)]
    alpha_values = [0.0, 0.1, 0.3, 0.5]

    for m, n in sizes:
        for alpha in alpha_values:
            for rep in range(N_REPS):
                s = make_base_params()
                s['M'] = m  # Override economy size
                s['N'] = n
                s['floor_c'] = FLOOR_C_BY_N[n]  # Floor calibrated at this N
                s.update({
                    'block': 'size',
                    'scenario_id': scenario_id,
                    'cell_id': cell_id,
                    'log_family': family,
                    'cost_type': cost_form,
                    'c0': COST_PARAMS[cost_form]['c0'],
                    'c1': COST_PARAMS[cost_form]['c1'],
                    'c2': COST_PARAMS[cost_form]['c2'],
                    'lookback': 50,
                    'cross_corr': 0.0,
                    'alpha': alpha,
                    'sharing_rule': SHARING_RULE,
                    'rep': rep,
                    'seed': cell_seed(cell_id, rep),
                    'alpha_endogenous': False,
                })
                scenarios.append(s)
                scenario_id += 1
        cell_id += 1
    return scenario_id, cell_id


def generate_cost_level_full_block(scenarios, scenario_id, cell_id):
    """
    Cost level full: laplace × (linear + quadratic) × 2 multipliers × 9 α × 5 reps = 180 runs
    Multipliers: 0.5 and 2.0 applied to c0, c1 and c2, so Φ(K) is scaled at every K.
    In the cost-level block c0 only moves the intercept of these two families.
    One cell per cost type; α values and multipliers share seeds within a cell.
    """
    family = 'laplace'
    cost_types = ['linear', 'quadratic']
    multipliers = [0.5, 2.0]

    for cost_form in cost_types:
        for mult in multipliers:
            for alpha in ALPHA_GRID:
                for rep in range(N_REPS):
                    s = make_base_params()
                    s.update({
                        'block': 'cost-level-full',
                        'scenario_id': scenario_id,
                        'cell_id': cell_id,
                        'log_family': family,
                        'cost_type': cost_form,
                        'c0': COST_PARAMS[cost_form]['c0'] * mult,
                        'c1': COST_PARAMS[cost_form]['c1'] * mult,
                        'c2': COST_PARAMS[cost_form]['c2'] * mult,
                        'cost_multiplier': mult,
                        'lookback': 50,
                        'cross_corr': 0.0,
                        'alpha': alpha,
                        'sharing_rule': SHARING_RULE,
                        'rep': rep,
                        'seed': cell_seed(cell_id, rep),
                        'alpha_endogenous': False,
                    })
                    scenarios.append(s)
                    scenario_id += 1
        cell_id += 1
    return scenario_id, cell_id


def generate_cost_level_high_block(scenarios, scenario_id, cell_id):
    """
    C35, cost level high: (laplace + t3) × power_law × multipliers {5, 10, 20} on c0 × α {0.1, 0.3, 0.5} × 5 reps
    = 90 runs (scenario ids 1800-1889). For the power law Φ(K) = c0 K^c1 the multiplier on c0 scales Φ at every K.
    One cell per family; α values and multipliers share seeds within a cell.
    """
    cost_form = 'power_law'
    multipliers = [5.0, 10.0, 20.0]
    alpha_values = [0.1, 0.3, 0.5]

    for family in ['laplace', 't3']:
        for mult in multipliers:
            for alpha in alpha_values:
                for rep in range(N_REPS):
                    s = make_base_params()
                    s.update({
                        'block': 'cost-level-high',
                        'scenario_id': scenario_id,
                        'cell_id': cell_id,
                        'log_family': family,
                        'cost_type': cost_form,
                        'c0': COST_PARAMS[cost_form]['c0'] * mult,
                        'c1': COST_PARAMS[cost_form]['c1'],
                        'c2': COST_PARAMS[cost_form]['c2'],
                        'cost_multiplier': mult,
                        'lookback': 50,
                        'cross_corr': 0.0,
                        'alpha': alpha,
                        'sharing_rule': SHARING_RULE,
                        'rep': rep,
                        'seed': cell_seed(cell_id, rep),
                        'alpha_endogenous': False,
                    })
                    scenarios.append(s)
                    scenario_id += 1
        cell_id += 1
    return scenario_id, cell_id


def generate_moment_block(scenarios, scenario_id):
    """
    C36, moment: the decision_rule='moment' counterpart of 255 loggain scenarios (scenario ids 1890-2144).
    Each moment scenario is a copy of its loggain counterpart with block 'moment', decision_rule 'moment' and
    'counterpart_id' = the counterpart's scenario_id; it keeps the counterpart's cell_id, so cell_seed gives the
    same seed (same five reps). Sub-blocks, in this order:
      main:              main block, power_law, 3 families × 9 α × 5 reps          (135)
      cost level:        cost-level-high, laplace and t3, c0 × {5, 20}, α {0.1, 0.3, 0.5} × 5 reps  (60)
      search p = 1:      search block, merge_thresh 1.0, 3 families, α {0.1, 0.3, 0.5} × 5 reps    (45)
      endogenous α:      endogenous-alpha block, power_law, 3 families × 5 reps (start α 0.1)     (15)
    """
    selectors = [
        lambda s: s['block'] == 'main' and s['cost_type'] == 'power_law',
        lambda s: s['block'] == 'cost-level-high' and s['cost_multiplier'] in (5.0, 20.0),
        lambda s: s['block'] == 'search' and s['merge_thresh'] == 1.0 and s['alpha'] in (0.1, 0.3, 0.5),
        lambda s: s['block'] == 'endogenous-alpha' and s['cost_type'] == 'power_law',
    ]
    base = list(scenarios)
    for sel in selectors:
        for c in base:
            if not sel(c):
                continue
            s = dict(c)
            s.update({'block': 'moment', 'scenario_id': scenario_id, 'decision_rule': 'moment',
                      'counterpart_id': c['scenario_id']})
            scenarios.append(s)
            scenario_id += 1
    return scenario_id


def generate_all_scenarios():
    """Generate all scenarios for Phase C pilot."""
    scenarios = []
    scenario_id = 0
    cell_id = 0

    scenario_id, cell_id = generate_main_block(scenarios, scenario_id)
    scenario_id, cell_id = generate_equal_split_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_cost_level_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_lookback_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_correlation_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_endogenous_alpha_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_rule_replay_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_floor_level_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_lookback500_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_search_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_size_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_cost_level_full_block(scenarios, scenario_id, cell_id)
    scenario_id, cell_id = generate_cost_level_high_block(scenarios, scenario_id, cell_id)
    scenario_id = generate_moment_block(scenarios, scenario_id)

    return scenarios


def set_burn_in_params(scenarios, T, burn_in):
    """Set T and burn_in for all scenarios."""
    for s in scenarios:
        s['T'] = T
        s['burn_in'] = burn_in


def write_scenarios_json(scenarios, output_path='pilot_c/scenarios.json'):
    """Write scenarios to JSON file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(scenarios, f, indent=2)

    print(f"Wrote {len(scenarios)} scenarios to {output_path}")
    return output_path


def get_burn_in_scenario(scenarios):
    """
    Get the burn-in scenario: main block, laplace, power_law, α=0.1.
    Returns one scenario per rep (5 total).
    """
    burn_in_scenarios = []
    for s in scenarios:
        if (s['block'] == 'main' and
            s['log_family'] == 'laplace' and
            s['cost_type'] == 'power_law' and
            abs(s['alpha'] - 0.1) < 0.001):
            burn_in_scenarios.append(s)
    return burn_in_scenarios


def main():
    """Generate Phase C pilot design."""
    scenarios = generate_all_scenarios()

    # Count by block
    blocks = {}
    for s in scenarios:
        block = s['block']
        blocks[block] = blocks.get(block, 0) + 1

    print("Phase C Pilot Design")
    print("=" * 50)
    print(f"Fixed parameters:")
    print(f"  M=N={M}, T={T}, burn_in={BURN_IN}")
    print(f"  merge_thresh={SEARCH_PROB}")
    print(f"  growth_process={GROWTH_PROCESS}")
    print(f"  mu_range={MU_RANGE}, sigma_range={IQR_RANGE}")
    print(f"  floor_c={FLOOR_C:.10f} (exponent=1.06)")
    print(f"  metric_every={METRIC_EVERY}")
    print(f"  α grid: {ALPHA_GRID}")
    print()
    print("Blocks:")
    for block, count in blocks.items():
        print(f"  {block}: {count} runs")
    print(f"  Total: {len(scenarios)} runs")
    print()

    # C44: pilot_c/scenarios.json also holds the 60 loggain twins of pilot D's alpha-gap and alpha-0.9 scenarios
    # (ids 2145-2204, pilot_design_d.generate_pilot_c_scenarios); generate_all_scenarios() stays the 2,145 above.
    # C44b: and the 50 loggain twins of pilot D's normal lookback cells (ids 2205-2254).
    import pilot_design_d
    scenarios = pilot_design_d.generate_pilot_c_scenarios()
    print(f"  C44/C44b loggain twins: {len(scenarios) - 2145} runs; file total {len(scenarios)}")
    output_path = write_scenarios_json(scenarios)

    # Print burn-in scenario info
    burn_in = get_burn_in_scenario(scenarios)
    print(f"\nBurn-in scenarios (laplace/power_law/α=0.1): {len(burn_in)} runs")

    return scenarios


if __name__ == '__main__':
    main()
