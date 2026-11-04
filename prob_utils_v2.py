import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union
from itertools import product
from functools import lru_cache


def discretize_data(
    data: pd.DataFrame,
    n_bins: int = 3,
    method: str = 'quantile',
    exclude_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:

    if exclude_cols is None:
        exclude_cols = []

    data_disc = data.copy()
    bin_info = {}

    for col in data.columns:
        if col in exclude_cols:
            continue

        n_unique = data[col].nunique()


        if n_unique <= n_bins:

            unique_vals = sorted(data[col].unique())
            val_map = {v: i for i, v in enumerate(unique_vals)}
            data_disc[col] = data[col].map(val_map)
            bin_info[col] = {
                'type': 'categorical',
                'mapping': val_map,
                'n_levels': len(unique_vals)
            }
        else:

            if method == 'quantile':
                try:
                    data_disc[col], bins = pd.qcut(
                        data[col], q=n_bins, labels=range(n_bins),
                        retbins=True, duplicates='drop'
                    )
                except ValueError:

                    data_disc[col], bins = pd.cut(
                        data[col], bins=n_bins, labels=range(n_bins), retbins=True
                    )
            else:
                data_disc[col], bins = pd.cut(
                    data[col], bins=n_bins, labels=range(n_bins), retbins=True
                )


            data_disc[col] = data_disc[col].astype(int)
            bin_info[col] = {
                'type': 'continuous',
                'bins': bins,
                'n_levels': n_bins
            }

    return data_disc, bin_info


def build_joint_prob_table(
    data: pd.DataFrame,
    smoothing: float = 0.0
) -> pd.DataFrame:

    columns = list(data.columns)
    n = len(data)


    counts = data.groupby(columns).size().reset_index(name='count')


    levels = {col: sorted(data[col].unique()) for col in columns}

    full_grid = pd.DataFrame(
        list(product(*[levels[col] for col in columns])),
        columns=columns
    )


    jpt = full_grid.merge(counts, on=columns, how='left')
    jpt['count'] = jpt['count'].fillna(0)


    if smoothing > 0:
        jpt['count'] = jpt['count'] + smoothing
        total = jpt['count'].sum()
    else:
        total = n


    jpt['prob'] = jpt['count'] / total

    return jpt


def get_marginal_prob(
    jpt: pd.DataFrame,
    variables: List[str],
    values: Dict[str, Any]
) -> float:


    mask = pd.Series([True] * len(jpt))
    for var in variables:
        if var in values:
            mask &= (jpt[var] == values[var])

    return jpt.loc[mask, 'prob'].sum()


def get_conditional_prob(
    jpt: pd.DataFrame,
    var: List[str],
    cond: Optional[List[str]],
    values: Dict[str, Any]
) -> float:

    if cond is None or len(cond) == 0:
        return get_marginal_prob(jpt, var, values)


    all_vars = var + cond
    p_joint = get_marginal_prob(jpt, all_vars, values)


    p_cond = get_marginal_prob(jpt, cond, values)

    if p_cond == 0:
        return 0.0

    return p_joint / p_cond


class QopComputer:


    def __init__(self, data: pd.DataFrame, smoothing: float = 1e-10):

        self.data = data
        self.columns = list(data.columns)
        self.n = len(data)
        self.smoothing = smoothing


        self.jpt = build_joint_prob_table(data, smoothing)


        self.levels = {col: sorted(data[col].unique()) for col in self.columns}


        self._cache = {}

    def get_prob(self, var: List[str], cond: Optional[List[str]],
                 values: Dict[str, Any]) -> float:

        return get_conditional_prob(self.jpt, var, cond, values)

    def compute(self, qop_elem: Any, qop: Dict, values: Dict[str, Any]) -> float:


        if isinstance(qop_elem, (int, float)):
            return float(qop_elem)

        if not isinstance(qop_elem, dict):
            raise ValueError(f"Invalid qop_elem type: {type(qop_elem)}")

        op_type = qop_elem.get("type", "none")

        if op_type == "none":
            return self._compute_none(qop_elem, qop, values)
        elif op_type == "sumset":
            return self._compute_sumset(qop_elem, qop, values)
        elif op_type == "prop6":
            return self._compute_prop6(qop_elem, qop, values)
        elif op_type == "prop7":
            return self._compute_prop7(qop_elem, qop, values)
        elif op_type == "frac_cond":
            return self._compute_frac_cond(qop_elem, qop, values)
        else:
            raise ValueError(f"Unknown Qop type: {op_type}")

    def _compute_none(self, qop_elem: Dict, qop: Dict, values: Dict) -> float:

        interv = qop_elem["param"].get("interv", [])

        if len(interv) > 0:
            interv_key = ",".join(interv)
            return self.compute(qop[interv_key], qop, values)
        else:

            var = list(values.keys())
            return get_marginal_prob(self.jpt, var, values)

    def _compute_sumset(self, qop_elem: Dict, qop: Dict, values: Dict) -> float:

        sumset = qop_elem["param"]["sumset"]
        interv = qop_elem["param"].get("interv", [])

        total = 0.0


        sumset_levels = [self.levels[var] for var in sumset]

        for combo in product(*sumset_levels):
            joint_values = dict(values)
            for var, level in zip(sumset, combo):
                joint_values[var] = level

            if len(interv) > 0:
                interv_key = ",".join(interv)
                prob = self.compute(qop[interv_key], qop, joint_values)
            else:
                prob = get_marginal_prob(self.jpt, list(joint_values.keys()), joint_values)

            total += prob

        return total

    def _compute_prop6(self, qop_elem: Dict, qop: Dict, values: Dict) -> float:

        param = qop_elem["param"]
        num_var = param["num.var"]
        den_var = param["den.var"]
        den_cond = param.get("den.cond", [])


        n = len(self.data)


        mask_joint = pd.Series([True] * n, index=self.data.index)
        for var in num_var:
            if var in values:
                mask_joint &= (self.data[var] == values[var])
        n_joint = mask_joint.sum()


        mask_z = pd.Series([True] * n, index=self.data.index)
        for var in den_cond:
            if var in values:
                mask_z &= (self.data[var] == values[var])
        n_z = mask_z.sum()


        mask_den_z = mask_z.copy()
        for var in den_var:
            if var in values:
                mask_den_z &= (self.data[var] == values[var])
        n_den_z = mask_den_z.sum()


        num_combos = 1
        for var in num_var:
            num_combos *= len(self.levels[var])


        p_joint = (n_joint + self.smoothing) / (n + self.smoothing * num_combos)


        den_levels = 1
        for var in den_var:
            den_levels *= len(self.levels[var])

        if n_z + self.smoothing * den_levels > 0:
            p_den_given_z = (n_den_z + self.smoothing) / (n_z + self.smoothing * den_levels)
        else:
            p_den_given_z = 0.0


        if p_den_given_z == 0:
            return 0.0

        return p_joint / p_den_given_z
    def _compute_prop7(self, qop_elem: Dict, qop: Dict, values: Dict) -> float:

        param = qop_elem["param"]


        key1 = ",".join(param["num.prod1"]) if param["num.prod1"] else "obs"
        key2 = ",".join(param["num.prod2"]) if param["num.prod2"] else "obs"
        key_den = ",".join(param["den"]) if param["den"] else "obs"


        if key1 in qop:
            num_prod1 = self.compute(qop[key1], qop, values)
        else:
            num_prod1 = get_marginal_prob(self.jpt, list(values.keys()), values)

        if key2 in qop:
            num_prod2 = self.compute(qop[key2], qop, values)
        else:
            num_prod2 = get_marginal_prob(self.jpt, list(values.keys()), values)

        if key_den in qop:
            den = self.compute(qop[key_den], qop, values)
        else:
            den = get_marginal_prob(self.jpt, list(values.keys()), values)

        if den == 0:
            if num_prod1 * num_prod2 == 0:
                return 0.0
            else:
                raise ValueError("Denominator is zero but numerator is not!")

        return (num_prod1 * num_prod2) / den

    def _compute_frac_cond(self, qop_elem: Dict, qop: Dict, values: Dict) -> float:

        param = qop_elem["param"]
        prob_key = param.get("prob", "")
        den_sumset = param.get("den.sumset", [])


        if prob_key and prob_key in qop:
            num = self.compute(qop[prob_key], qop, values)
        else:
            num = get_marginal_prob(self.jpt, list(values.keys()), values)


        if len(den_sumset) == 0:
            return num

        den = 0.0
        sumset_levels = [self.levels[var] for var in den_sumset]

        for combo in product(*sumset_levels):
            sum_values = dict(values)
            for var, level in zip(den_sumset, combo):
                sum_values[var] = level

            if prob_key and prob_key in qop:
                prob = self.compute(qop[prob_key], qop, sum_values)
            else:
                prob = get_marginal_prob(self.jpt, list(sum_values.keys()), sum_values)

            den += prob

        if den == 0:
            return 0.0

        return num / den


def compute_qop(
    dat: pd.DataFrame,
    qop_elem: Any,
    qop: Dict,
    values: Dict[str, Any],
    joint_prob_table: Optional[pd.DataFrame] = None,
    smoothing: float = 1e-10
) -> Tuple[float, pd.DataFrame]:

    computer = QopComputer(dat, smoothing=smoothing)
    prob = computer.compute(qop_elem, qop, values)
    return prob, computer.jpt


def get_cond_prob(
    dat: pd.DataFrame,
    var: List[str],
    cond: Optional[List[str]],
    vals: Dict[str, Any]
) -> float:

    n = len(dat)


    all_vars = var + (cond if cond else [])

    mask_num = pd.Series([True] * n, index=dat.index)
    for v in all_vars:
        if v in vals:
            mask_num &= (dat[v] == vals[v])

    num = mask_num.sum()


    if cond and len(cond) > 0:
        mask_den = pd.Series([True] * n, index=dat.index)
        for v in cond:
            if v in vals:
                mask_den &= (dat[v] == vals[v])
        den = mask_den.sum()
    else:
        den = n

    if den == 0:
        return 0.0

    return num / den


def get_levels(dat: pd.DataFrame, varname: str) -> List[Any]:

    return sorted(dat[varname].unique().tolist())


def estimate_causal_effect_from_qop(
    data: pd.DataFrame,
    qop: Dict,
    query: str,
    treatment: str,
    outcome: str,
    treatment_values: Optional[List[Any]] = None,
    outcome_value: Any = 1,
    discretize: bool = True,
    n_bins: int = 3,
    smoothing: float = 1e-10
) -> Dict:


    if discretize:
        data_disc, bin_info = discretize_data(data, n_bins=n_bins)
    else:
        data_disc = data
        bin_info = {}


    if treatment_values is None:
        treatment_values = sorted(data_disc[treatment].unique())


    computer = QopComputer(data_disc, smoothing=smoothing)


    all_vars = list(data_disc.columns)


    effects = {}

    qop_elem = qop.get(query)
    if qop_elem is None:
        raise ValueError(f"Query '{query}' not found in Qop")

    for x_val in treatment_values:

        total_prob = 0.0

        other_vars = [v for v in all_vars if v != treatment and v != outcome]

        if len(other_vars) == 0:

            values = {treatment: x_val, outcome: outcome_value}
            total_prob = computer.compute(qop_elem, qop, values)
        else:

            other_levels = [computer.levels[v] for v in other_vars]

            for combo in product(*other_levels):
                values = {treatment: x_val, outcome: outcome_value}
                for v, level in zip(other_vars, combo):
                    values[v] = level

                prob = computer.compute(qop_elem, qop, values)
                total_prob += prob

        effects[x_val] = total_prob


    result = {
        'effects': effects,
        'discretized': discretize,
        'bin_info': bin_info if discretize else None,
        'smoothing': smoothing
    }

    if len(treatment_values) == 2:
        result['ace'] = effects[max(treatment_values)] - effects[min(treatment_values)]

    return result


if __name__ == "__main__":
    print("=" * 60)
    print("DEMO: Optimized Probability Utilities")
    print("=" * 60)


    np.random.seed(42)
    n = 1000

    Z = np.random.binomial(1, 0.4, n)
    X = np.random.binomial(1, 0.3 + 0.4 * Z, n)
    Y = np.random.binomial(1, 0.2 + 0.3 * X + 0.2 * Z, n)

    data = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z})

    print(f"\nData: {n} rows")
    print(f"Means: X={X.mean():.3f}, Y={Y.mean():.3f}, Z={Z.mean():.3f}")


    print("\n--- Build Joint Probability Table ---")
    jpt = build_joint_prob_table(data, smoothing=1e-10)
    print(jpt)


    print("\n--- Test Conditional Probability ---")


    p = get_conditional_prob(jpt, ['Y'], ['X', 'Z'], {'Y': 1, 'X': 1, 'Z': 0})
    print(f"P(Y=1|X=1,Z=0) = {p:.4f}")


    mask = (data['X'] == 1) & (data['Z'] == 0)
    p_manual = data.loc[mask, 'Y'].mean()
    print(f"Manual check:   {p_manual:.4f}")


    print("\n--- Test Discretization ---")

    np.random.seed(42)
    Z_cont = np.random.normal(0, 1, n)
    X = np.random.binomial(1, 1 / (1 + np.exp(-Z_cont)), n)
    Y = np.random.binomial(1, 1 / (1 + np.exp(-(0.5 * X + 0.3 * Z_cont))), n)

    data_cont = pd.DataFrame({'X': X, 'Y': Y, 'Z': Z_cont})

    print(f"\nContinuous Z: mean={Z_cont.mean():.3f}, std={Z_cont.std():.3f}")


    data_disc, bin_info = discretize_data(data_cont, n_bins=3)
    print(f"\nDiscretized Z levels: {sorted(data_disc['Z'].unique())}")
    print(f"Bin info: {bin_info['Z']}")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
