import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable, Union
from itertools import product
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial


from prob_utils_v2 import (
    discretize_data,
    build_joint_prob_table,
    get_marginal_prob,
    get_conditional_prob,
    QopComputer
)

from idp import idp
from pag_utils import get_poss_ancestors


def parse_pag_string(pag_string: str) -> Tuple[np.ndarray, List[str]]:


    pag_string = re.sub(r'\d+\.\s*', '', pag_string)
    pag_string = re.sub(r'\n+', ',', pag_string)
    pag_string = re.sub(r'\s{2,}', ',', pag_string)

    edges_str = [e.strip() for e in pag_string.split(',')]
    edges_str = [e for e in edges_str if e]

    variables = set()
    edges = []

    patterns = [
        (' <--> ', 'bidirected'),
        (' <-> ', 'bidirected'),
        (' o--> ', 'circle_arrow'),
        (' o-> ', 'circle_arrow'),
        (' <--o ', 'arrow_circle'),
        (' <-o ', 'arrow_circle'),
        (' o--o ', 'circle_circle'),
        (' o-o ', 'circle_circle'),
        (' --> ', 'directed'),
        (' -> ', 'directed'),
        (' -- ', 'undirected'),
    ]

    for edge_str in edges_str:
        edge_str = edge_str.strip()

        for pattern, edge_type in patterns:
            if pattern in edge_str:
                parts = edge_str.split(pattern)
                if len(parts) == 2:
                    var1, var2 = parts[0].strip(), parts[1].strip()
                    variables.add(var1)
                    variables.add(var2)
                    edges.append((var1, var2, edge_type))
                break

    variables = sorted(list(variables))
    n = len(variables)

    if n == 0:
        raise ValueError("Không tìm thấy biến nào trong PAG string")

    amat = np.zeros((n, n), dtype=int)

    def idx(name):
        return variables.index(name)

    for var1, var2, edge_type in edges:
        i, j = idx(var1), idx(var2)

        if edge_type == 'directed':
            amat[i, j] = 3
            amat[j, i] = 2
        elif edge_type == 'bidirected':
            amat[i, j] = 2
            amat[j, i] = 2
        elif edge_type == 'circle_arrow':
            amat[i, j] = 1
            amat[j, i] = 2
        elif edge_type == 'arrow_circle':
            amat[i, j] = 2
            amat[j, i] = 1
        elif edge_type == 'circle_circle':
            amat[i, j] = 1
            amat[j, i] = 1
        elif edge_type == 'undirected':
            amat[i, j] = 3
            amat[j, i] = 3

    return amat, variables


def _estimate_percentile_bounds(
    bootstrap_estimates: np.ndarray,
    confidence_level: float = 0.95
) -> Tuple[float, float]:

    alpha = 1 - confidence_level
    lower = np.percentile(bootstrap_estimates, 100 * alpha / 2)
    upper = np.percentile(bootstrap_estimates, 100 * (1 - alpha / 2))
    return (float(lower), float(upper))


def _compute_effects_from_data(
    data_disc: pd.DataFrame,
    qop: Dict,
    qop_elem: Any,
    treatment: str,
    outcome: str,
    treatment_levels: List,
    outcome_value: Any,
    smoothing: float
) -> Dict[Any, float]:

    computer = QopComputer(data_disc, smoothing=smoothing)

    effects = {}
    for x_val in treatment_levels:
        values = {treatment: x_val, outcome: outcome_value}
        prob = computer.compute(qop_elem, qop, values)
        effects[x_val] = prob

    return effects


def _bootstrap_single_estimate(
    args: Tuple
) -> Dict[Any, float]:

    (seed, data_disc, qop, qop_elem, treatment, outcome,
     treatment_levels, outcome_value, smoothing) = args

    rng = np.random.RandomState(seed)
    n = len(data_disc)
    indices = rng.choice(n, size=n, replace=True)
    boot_data = data_disc.iloc[indices].reset_index(drop=True)

    try:
        effects = _compute_effects_from_data(
            boot_data, qop, qop_elem, treatment, outcome,
            treatment_levels, outcome_value, smoothing
        )
        return effects
    except Exception:
        return None


def bootstrap_confidence_intervals(
    data_disc: pd.DataFrame,
    qop: Dict,
    qop_elem: Any,
    treatment: str,
    outcome: str,
    treatment_levels: List,
    outcome_value: Any,
    smoothing: float,
    n_bootstrap: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
    n_jobs: int = 1,
    show_progress: bool = True
) -> Dict:


    point_estimates = _compute_effects_from_data(
        data_disc, qop, qop_elem, treatment, outcome,
        treatment_levels, outcome_value, smoothing
    )


    rng = np.random.RandomState(seed)
    seeds = rng.randint(0, 2**31 - 1, size=n_bootstrap)


    args_list = [
        (s, data_disc, qop, qop_elem, treatment, outcome,
         treatment_levels, outcome_value, smoothing)
        for s in seeds
    ]


    bootstrap_results = []

    if n_jobs == 1:

        iterator = args_list
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(args_list, desc="Bootstrap")
            except ImportError:
                pass

        for args in iterator:
            result = _bootstrap_single_estimate(args)
            if result is not None:
                bootstrap_results.append(result)
    else:

        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            results = list(executor.map(_bootstrap_single_estimate, args_list))
            bootstrap_results = [r for r in results if r is not None]

    n_valid = len(bootstrap_results)

    if n_valid < 10:
        return {
            'point_estimates': point_estimates,
            'bootstrap_mean': None,
            'bootstrap_std': None,
            'ci_lower': None,
            'ci_upper': None,
            'ace_ci': None,
            'n_valid': n_valid,
            'error': 'Too few valid bootstrap samples'
        }


    effects_arrays = {level: [] for level in treatment_levels}
    for result in bootstrap_results:
        for level in treatment_levels:
            if level in result:
                effects_arrays[level].append(result[level])


    bootstrap_mean = {}
    bootstrap_std = {}
    ci_lower = {}
    ci_upper = {}

    for level in treatment_levels:
        arr = np.array(effects_arrays[level])
        arr = arr[np.isfinite(arr)]

        if len(arr) > 0:
            bootstrap_mean[level] = float(np.mean(arr))
            bootstrap_std[level] = float(np.std(arr))
            ci_lower[level], ci_upper[level] = _estimate_percentile_bounds(arr, confidence_level)
        else:
            bootstrap_mean[level] = None
            bootstrap_std[level] = None
            ci_lower[level] = None
            ci_upper[level] = None


    ace_ci = None
    if len(treatment_levels) == 2:
        level_0, level_1 = min(treatment_levels), max(treatment_levels)
        ace_bootstrap = np.array(effects_arrays[level_1]) - np.array(effects_arrays[level_0])
        ace_bootstrap = ace_bootstrap[np.isfinite(ace_bootstrap)]
        if len(ace_bootstrap) > 0:
            ace_ci = _estimate_percentile_bounds(ace_bootstrap, confidence_level)

    return {
        'point_estimates': point_estimates,
        'bootstrap_mean': bootstrap_mean,
        'bootstrap_std': bootstrap_std,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ace_ci': ace_ci,
        'n_valid': n_valid,
        'confidence_level': confidence_level
    }


def estimate_causal_effect(
    data: pd.DataFrame,
    pag_string: str,
    treatment: str,
    outcome: str,
    discretize: bool = True,
    n_bins: int = 3,
    smoothing: float = 1e-10,
    bootstrap: bool = False,
    n_bootstrap: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
    n_jobs: int = 1,
    verbose: bool = False
) -> Dict:

    result = {
        'treatment': treatment,
        'outcome': outcome,
        'identifiable': False,
        'effects': {},
        'ace': None,
        'formula': None,
        'discretized': False,
        'n_samples': len(data),
        'error': None
    }

    try:

        amat, all_names = parse_pag_string(pag_string)

        if verbose:
            print(f"Variables: {all_names}")
            print(f"Adjacency matrix:\n{amat}")


        if treatment not in all_names:
            result['error'] = f"Treatment '{treatment}' not in PAG"
            return result
        if outcome not in all_names:
            result['error'] = f"Outcome '{outcome}' not in PAG"
            return result


        for var in all_names:
            if var not in data.columns:
                result['error'] = f"Variable '{var}' in PAG not in data"
                return result


        x = [treatment]
        y = [outcome]

        idp_result = idp(amat, x, y, all_names, verbose=verbose)

        result['identifiable'] = idp_result.id

        if not idp_result.id:
            result['error'] = f"P({outcome}|do({treatment})) not identifiable from PAG"
            return result

        result['formula'] = idp_result.Qexpr.get(idp_result.query, "")

        if verbose:
            print(f"\nIdentifiable: {idp_result.id}")
            print(f"Formula: {result['formula']}")


        data_subset = data[all_names].copy()


        if discretize:

            continuous_vars = []
            for var in all_names:
                if data_subset[var].nunique() > 10:
                    continuous_vars.append(var)

            if continuous_vars:
                if verbose:
                    print(f"\nDiscretizing: {continuous_vars}")

                data_disc, bin_info = discretize_data(
                    data_subset,
                    n_bins=n_bins,
                    exclude_cols=[v for v in all_names if v not in continuous_vars]
                )
                result['discretized'] = True
                result['bin_info'] = bin_info
            else:
                data_disc = data_subset
                for col in data_disc.columns:
                    unique_vals = sorted(data_disc[col].unique())
                    val_map = {v: i for i, v in enumerate(unique_vals)}
                    data_disc[col] = data_disc[col].map(val_map)
        else:
            data_disc = data_subset

        result['n_samples_used'] = len(data_disc.dropna())


        qop = idp_result.Qop
        query = idp_result.query
        qop_elem = qop[query]


        computer = QopComputer(data_disc.dropna(), smoothing=smoothing)


        treatment_levels = sorted(data_disc[treatment].unique())
        outcome_value = max(data_disc[outcome].unique())


        effects = {}

        for x_val in treatment_levels:
            if verbose:
                print(f"\nComputing P({outcome}={outcome_value}|do({treatment}={x_val}))...")


            values = {treatment: x_val, outcome: outcome_value}
            prob = computer.compute(qop_elem, qop, values)

            effects[x_val] = prob

            if verbose:
                print(f"  = {prob:.6f}")

        result['effects'] = effects


        if len(treatment_levels) == 2:
            result['ace'] = effects[max(treatment_levels)] - effects[min(treatment_levels)]


        if bootstrap:
            if verbose:
                print(f"\nComputing bootstrap CI ({n_bootstrap} samples)...")

            boot_result = bootstrap_confidence_intervals(
                data_disc=data_disc.dropna(),
                qop=qop,
                qop_elem=qop_elem,
                treatment=treatment,
                outcome=outcome,
                treatment_levels=treatment_levels,
                outcome_value=outcome_value,
                smoothing=smoothing,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                seed=seed,
                n_jobs=n_jobs,
                show_progress=verbose
            )

            result['ci_lower'] = boot_result['ci_lower']
            result['ci_upper'] = boot_result['ci_upper']
            result['ace_ci'] = boot_result['ace_ci']
            result['bootstrap_mean'] = boot_result['bootstrap_mean']
            result['bootstrap_std'] = boot_result['bootstrap_std']
            result['n_bootstrap_valid'] = boot_result['n_valid']
            result['confidence_level'] = confidence_level

        return result

    except Exception as e:
        result['error'] = str(e)
        import traceback
        if verbose:
            traceback.print_exc()
        return result


def print_result(result: Dict) -> None:
    print("=" * 70)
    print("CAUSAL EFFECT ESTIMATION (IDP Algorithm)")
    print("=" * 70)

    print(f"\nTreatment: {result['treatment']}")
    print(f"Outcome: {result['outcome']}")
    print(f"Samples: {result.get('n_samples_used', result['n_samples'])}")
    print(f"Discretized: {result.get('discretized', False)}")

    print(f"\nIdentifiable: {result['identifiable']}")

    if result.get('error'):
        print(f"Error: {result['error']}")
        return

    if result.get('formula'):
        print(f"Formula: {result['formula']}")

    print(f"\nCausal Effects:")

    has_ci = 'ci_lower' in result and result['ci_lower'] is not None
    conf_level = result.get('confidence_level', 0.95) * 100

    for x_val, prob in sorted(result.get('effects', {}).items()):
        line = f"  P({result['outcome']}=1 | do({result['treatment']}={x_val})) = {prob:.4f}"

        if has_ci and x_val in result['ci_lower'] and result['ci_lower'][x_val] is not None:
            ci_l = result['ci_lower'][x_val]
            ci_u = result['ci_upper'][x_val]
            line += f"  [{conf_level:.0f}% CI: {ci_l:.4f}, {ci_u:.4f}]"

        print(line)

    if result.get('ace') is not None:
        ace_line = f"\nACE: {result['ace']:.4f}"

        if 'ace_ci' in result and result['ace_ci'] is not None:
            ace_ci = result['ace_ci']
            ace_line += f"  [{conf_level:.0f}% CI: {ace_ci[0]:.4f}, {ace_ci[1]:.4f}]"

        print(ace_line)

    if has_ci:
        print(f"\n(Bootstrap: {result.get('n_bootstrap_valid', 'N/A')} valid samples)")
        print(f"\nACE: {result['ace']:.4f}")


if __name__ == "__main__":
    print("=" * 70)
    print("DEMO: ESTIMATE CAUSAL EFFECT (IDP + Bootstrap CI)")
    print("=" * 70)


    print("\n" + "-" * 70)
    print("TEST 1: Binary data with Bootstrap CI")
    print("-" * 70)

    np.random.seed(42)
    n = 1000

    Z = np.random.binomial(1, 0.4, n)
    X = np.random.binomial(1, 0.3 + 0.4 * Z, n)
    Y = np.random.binomial(1, 0.2 + 0.3 * X + 0.2 * Z, n)

    data1 = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

    result1 = estimate_causal_effect(
        data=data1,
        pag_string="Z -> X, X -> Y, Z -> Y",
        treatment="X",
        outcome="Y",
        discretize=False,
        bootstrap=True,
        n_bootstrap=200,
        confidence_level=0.95,
        seed=42,
        verbose=False
    )

    print_result(result1)


    print("\n--- Manual verification (backdoor adjustment) ---")
    p_z0 = (data1['Z'] == 0).mean()
    p_z1 = (data1['Z'] == 1).mean()

    p_y1_x0_z0 = data1.loc[(data1['X'] == 0) & (data1['Z'] == 0), 'Y'].mean()
    p_y1_x0_z1 = data1.loc[(data1['X'] == 0) & (data1['Z'] == 1), 'Y'].mean()
    p_y1_x1_z0 = data1.loc[(data1['X'] == 1) & (data1['Z'] == 0), 'Y'].mean()
    p_y1_x1_z1 = data1.loc[(data1['X'] == 1) & (data1['Z'] == 1), 'Y'].mean()

    p_y_do_x0 = p_y1_x0_z0 * p_z0 + p_y1_x0_z1 * p_z1
    p_y_do_x1 = p_y1_x1_z0 * p_z0 + p_y1_x1_z1 * p_z1

    print(f"P(Y=1|do(X=0)) = {p_y_do_x0:.4f}")
    print(f"P(Y=1|do(X=1)) = {p_y_do_x1:.4f}")
    print(f"ACE = {p_y_do_x1 - p_y_do_x0:.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
