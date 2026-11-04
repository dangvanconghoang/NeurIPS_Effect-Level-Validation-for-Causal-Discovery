from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pytetrad.tools.TetradSearch import TetradSearch
import edu.cmu.tetrad.data as td


NODES = ("web3", "skill", "pvp", "total_pve_battle", "total_session", "r1")
TREATMENT = "pvp"
OUTCOME = "r1"
SAFE_ERROR_PP = 5.0

DAG_ALGORITHMS: dict[str, Callable[[TetradSearch], None]] = {
    "pc": lambda search: search.run_pc(),
    "boss": lambda search: search.run_boss(),
    "grasp": lambda search: search.run_grasp(),
}
ALL_ALGORITHMS: dict[str, Callable[[TetradSearch], None]] = {
    **DAG_ALGORITHMS,
    "fci": lambda search: search.run_fci(),
}


@dataclass(frozen=True)
class Regime:
    name: str
    direct_treatment_effect: float
    treatment_to_mediator: float
    pre_treatment_covariates: bool
    latent_confounding: bool = False
    nonlinear_skill: bool = False
    skill_to_treatment: float = 0.45
    skill_to_outcome: float = 0.35

REGIMES = {
    "identifiable": Regime("identifiable", 0.80, 0.0, pre_treatment_covariates=True),
    "latent_confounder": Regime(
        "latent_confounder", 0.80, 0.0, pre_treatment_covariates=True, latent_confounding=True
    ),
    "orientation_ambiguous": Regime(
        "orientation_ambiguous",
        0.80,
        0.0,
        pre_treatment_covariates=True,
        nonlinear_skill=True,
        skill_to_treatment=1.20,
        skill_to_outcome=1.00,
    ),
    "null": Regime("null_effect", 0.0, 0.0, pre_treatment_covariates=True),
    "mediated_total_effect": Regime("mediated_total_effect", 0.25, 1.0, pre_treatment_covariates=False),
}


def expit(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def skill_signal(skill: np.ndarray, nonlinear: bool) -> np.ndarray:

    return (skill**2 - 1.0) if nonlinear else skill


def simulate(regime: Regime, n: int, seed: int) -> tuple[pd.DataFrame, float, nx.DiGraph]:

    rng = np.random.default_rng(seed)
    web3 = rng.binomial(1, 0.48, n)
    skill = rng.normal(0.0, 1.0, n)
    signal = skill_signal(skill, regime.nonlinear_skill)
    hidden = rng.normal(0.0, 1.0, n) if regime.latent_confounding else np.zeros(n)
    epsilon_battle = rng.normal(0.0, 1.4, n)
    epsilon_session = rng.normal(0.0, 0.9, n)

    if regime.pre_treatment_covariates:
        battles = 6.0 + 1.10 * skill + epsilon_battle
        sessions = 2.0 + 0.30 * battles + epsilon_session
        treatment_probability = expit(
            -1.95
            + 0.90 * web3
            + regime.skill_to_treatment * signal
            + 0.08 * battles
            + 0.14 * sessions
            + 1.35 * hidden
        )
        pvp = rng.binomial(1, treatment_probability)

        def mediators_under(_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return battles, sessions

    else:
        treatment_probability = expit(-1.75 + 1.05 * web3 + 0.65 * skill + 1.35 * hidden)
        pvp = rng.binomial(1, treatment_probability)

        def mediators_under(treatment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            battles = 6.0 + regime.treatment_to_mediator * 4.0 * treatment + 1.10 * skill + epsilon_battle
            sessions = (
                2.0
                + regime.treatment_to_mediator * 1.80 * treatment
                + 0.30 * battles
                + epsilon_session
            )
            return battles, sessions

        battles, sessions = mediators_under(pvp)

    def retention_probability(treatment: np.ndarray) -> np.ndarray:
        counterfactual_battles, counterfactual_sessions = mediators_under(treatment)
        return expit(
            -0.15
            + regime.direct_treatment_effect * treatment
            + 0.50 * web3
            + regime.skill_to_outcome * signal
            + 0.13 * counterfactual_battles
            + 0.14 * counterfactual_sessions
            + 1.10 * hidden
        )

    outcome_probability = retention_probability(pvp)
    r1 = rng.binomial(1, outcome_probability)
    true_ate = float(
        np.mean(retention_probability(np.ones(n, dtype=int)) - retention_probability(np.zeros(n, dtype=int)))
    )
    data = pd.DataFrame(
        {
            "web3": web3,
            "skill": skill,
            "pvp": pvp,
            "total_pve_battle": battles,
            "total_session": sessions,
            "r1": r1,
        }
    )
    return data, true_ate, true_graph(regime)


def true_graph(regime: Regime) -> nx.DiGraph:

    graph = nx.DiGraph()
    graph.add_nodes_from(NODES)
    if regime.pre_treatment_covariates:
        graph.add_edges_from(
            [
                ("skill", "total_pve_battle"),
                ("total_pve_battle", "total_session"),
                ("web3", "pvp"),
                ("skill", "pvp"),
                ("total_pve_battle", "pvp"),
                ("total_session", "pvp"),
                ("web3", "r1"),
                ("skill", "r1"),
                ("total_pve_battle", "r1"),
                ("total_session", "r1"),
            ]
        )
    else:
        graph.add_edges_from(
            [
                ("web3", "pvp"),
                ("skill", "pvp"),
                ("web3", "r1"),
                ("skill", "total_pve_battle"),
                ("skill", "r1"),
                ("total_pve_battle", "total_session"),
                ("total_pve_battle", "r1"),
                ("total_session", "r1"),
            ]
        )
        if regime.treatment_to_mediator != 0.0:
            graph.add_edges_from([("pvp", "total_pve_battle"), ("pvp", "total_session")])
    if regime.direct_treatment_effect != 0.0:
        graph.add_edge("pvp", "r1")
    if regime.latent_confounding:
        graph.add_node("hidden_h")
        graph.add_edges_from([("hidden_h", "pvp"), ("hidden_h", "r1")])
    return graph


def temporal_knowledge(regime: Regime) -> object:

    knowledge = td.Knowledge()
    if regime.pre_treatment_covariates:
        for variable in ("web3", "skill", "total_pve_battle", "total_session"):
            knowledge.setForbidden(TREATMENT, variable)
            knowledge.setForbidden(OUTCOME, variable)
        for variable in ("web3", "skill"):
            for other in set(NODES) - {variable}:
                knowledge.setForbidden(other, variable)
    else:
        baseline = {"web3", "skill"}
        mediators = {"total_pve_battle", "total_session"}
        for variable in baseline:
            for other in set(NODES) - {variable}:
                knowledge.setForbidden(other, variable)
        for mediator in mediators:
            knowledge.setForbidden(mediator, TREATMENT)
            knowledge.setForbidden(OUTCOME, mediator)
    knowledge.setForbidden(OUTCOME, TREATMENT)
    return knowledge


def parse_tetrad_graph(graph_text: str) -> tuple[nx.DiGraph, list[tuple[frozenset[str], str]]]:

    graph = nx.DiGraph()
    graph.add_nodes_from(NODES)
    unresolved: list[tuple[frozenset[str], str]] = []
    marks = ("<->", "o->", "<-o", "o-o", "---")
    for raw_line in str(graph_text).splitlines():
        line = raw_line.strip()
        if not line or ". " not in line:
            continue
        edge = line.split(". ", 1)[1]
        mark = next((candidate for candidate in marks if candidate in edge), None)
        if mark is not None:
            left, right = (part.strip() for part in edge.split(mark, 1))
            if left in graph and right in graph:
                unresolved.append((frozenset((left, right)), mark))
            continue
        if "-->" in edge:
            source, target = (part.strip() for part in edge.split("-->", 1))
            if source in graph and target in graph:
                graph.add_edge(source, target)
    return graph, unresolved


def query_relevant_uncertainty(unresolved: list[tuple[frozenset[str], str]]) -> bool:
    return any({TREATMENT, OUTCOME}.intersection(pair) for pair, _ in unresolved)


def fci_warnings(unresolved: list[tuple[frozenset[str], str]]) -> tuple[bool, bool, bool]:
    target_pair = frozenset((TREATMENT, OUTCOME))
    marks = [mark for pair, mark in unresolved if pair == target_pair]
    neighbourhood_marks = [
        mark for pair, mark in unresolved if {TREATMENT, OUTCOME}.intersection(pair)
    ]
    latent_neighbourhood_warning = any(mark == "<->" for mark in neighbourhood_marks)
    return bool(marks), "<->" in marks, latent_neighbourhood_warning


def directed_shd(estimated: nx.DiGraph, truth: nx.DiGraph) -> float:

    distance = 0
    for index, left in enumerate(NODES):
        for right in NODES[index + 1 :]:
            estimate = (estimated.has_edge(left, right), estimated.has_edge(right, left))
            reference = (truth.has_edge(left, right), truth.has_edge(right, left))
            if estimate == reference:
                continue
            if estimate == (reference[1], reference[0]) and sum(estimate) == 1:
                distance += 1
            else:
                distance += sum(estimate) + sum(reference)
    return float(distance)


def dowhy_adjustment_set(data: pd.DataFrame, graph: nx.DiGraph) -> list[str]:

    try:
        from dowhy import CausalModel
    except ModuleNotFoundError as error:
        raise RuntimeError("DoWhy is required: install the dependencies listed in README.md.") from error

    if not nx.has_path(graph, TREATMENT, OUTCOME):
        raise ValueError("no_total_effect_path")
    model = CausalModel(
        data=data,
        treatment=TREATMENT,
        outcome=OUTCOME,
        graph=graph,
        missing_nodes_as_confounders=True,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    if estimand is None:
        raise ValueError("unidentified")
    adjustment = estimand.get_backdoor_variables()
    if adjustment is None:
        raise ValueError("no_backdoor_adjustment")
    return sorted(variable for variable in adjustment if variable in data.columns and variable not in {TREATMENT, OUTCOME})


def design_matrix(data: pd.DataFrame, adjustment: list[str]) -> pd.DataFrame:

    design = data[[TREATMENT, *adjustment]].copy()
    if "skill" in adjustment:
        design["skill_sq"] = design["skill"] ** 2
    return sm.add_constant(design, has_constant="add")


def estimate_total_effect(data: pd.DataFrame, adjustment: list[str]) -> float:

    model = sm.GLM(data[OUTCOME], design_matrix(data, adjustment), family=sm.families.Binomial()).fit(cov_type="HC1")
    treated = data.copy()
    control = data.copy()
    treated[TREATMENT] = 1
    control[TREATMENT] = 0
    return float((model.predict(design_matrix(treated, adjustment)) - model.predict(design_matrix(control, adjustment))).mean())


def evalue_from_rr(risk_ratio: float) -> float:
    if risk_ratio <= 0 or not np.isfinite(risk_ratio):
        return np.nan
    risk_ratio = risk_ratio if risk_ratio >= 1 else 1 / risk_ratio
    return float(risk_ratio + np.sqrt(risk_ratio * (risk_ratio - 1)))


def reliability_diagnostics(
    data: pd.DataFrame,
    adjustment: list[str],
    estimate: float,
    seed: int,
    tolerance: float,
    evalue_threshold: float,
    subsamples: int,
) -> dict[str, float | bool]:

    rng = np.random.default_rng(seed)
    placebo = data.copy()
    placebo[TREATMENT] = rng.permutation(placebo[TREATMENT].to_numpy())
    placebo_estimate = estimate_total_effect(placebo, adjustment)
    subset_estimates = []
    for _ in range(subsamples):
        indices = rng.choice(len(data), size=int(0.8 * len(data)), replace=False)
        subset_estimates.append(estimate_total_effect(data.iloc[indices].reset_index(drop=True), adjustment))
    max_subsample_deviation = float(np.max(np.abs(np.asarray(subset_estimates) - estimate)))

    poisson = sm.GLM(data[OUTCOME], design_matrix(data, adjustment), family=sm.families.Poisson()).fit(cov_type="HC1")
    e_value = evalue_from_rr(float(np.exp(poisson.params[TREATMENT])))
    placebo_pass = abs(placebo_estimate) <= tolerance
    subsample_pass = max_subsample_deviation <= tolerance
    evalue_pass = bool(e_value >= evalue_threshold)
    return {
        "placebo_estimate": placebo_estimate,
        "subsample_max_deviation": max_subsample_deviation,
        "e_value": e_value,
        "placebo_pass": placebo_pass,
        "subsample_pass": subsample_pass,
        "evalue_pass": evalue_pass,
        "all_checks_pass": bool(placebo_pass and subsample_pass and evalue_pass),
    }


def discover_one(
    data: pd.DataFrame,
    regime: Regime,
    algorithm: str,
    alpha: float,
    truth: nx.DiGraph,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    search = TetradSearch(data[list(NODES)])
    search.set_verbose(False)
    search.use_degenerate_gaussian_score()
    search.use_degenerate_gaussian_test()
    search.params.set("alpha", alpha)
    search.knowledge = temporal_knowledge(regime)
    ALL_ALGORITHMS[algorithm](search)
    graph, unresolved = parse_tetrad_graph(search.get_string())
    target_unresolved, target_bidirected, latent_neighbourhood_warning = fci_warnings(unresolved)
    record: dict[str, object] = {
        "execution_status": "ok",
        "gate_status": "reject_unset",
        "estimate": np.nan,
        "adjustment_set": "",
        "shd": np.nan if algorithm == "fci" else directed_shd(graph, truth),
        "fci_target_unresolved": target_unresolved if algorithm == "fci" else False,
        "fci_target_bidirected": target_bidirected if algorithm == "fci" else False,
        "fci_latent_neighbourhood_warning": latent_neighbourhood_warning if algorithm == "fci" else False,
        "placebo_estimate": np.nan,
        "subsample_max_deviation": np.nan,
        "e_value": np.nan,
        "placebo_pass": False,
        "subsample_pass": False,
        "evalue_pass": False,
        "all_checks_pass": False,
    }
    if algorithm == "fci":
        record["gate_status"] = "not_evaluated_pag"
        return record
    if query_relevant_uncertainty(unresolved):
        record["gate_status"] = "reject_query_endpoint_uncertainty"
        return record
    try:
        adjustment = dowhy_adjustment_set(data, graph)
    except ValueError as error:
        record["gate_status"] = f"reject_{error}"
        return record
    record["adjustment_set"] = ",".join(adjustment)
    record["estimate"] = estimate_total_effect(data, adjustment)
    record["gate_status"] = "pass"
    record.update(
        reliability_diagnostics(
            data,
            adjustment,
            float(record["estimate"]),
            seed,
            args.safe_error_pp / 100,
            args.evalue_threshold,
            args.subsamples,
        )
    )
    return record


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for regime, group in runs.groupby("regime", sort=False):
        dag = group[group.algorithm != "fci"]
        dag_completed = dag[dag.execution_status == "ok"]
        passing = dag_completed[dag_completed.gate_status == "pass"]
        safe = passing[passing.safe]
        all_checks = passing[passing.all_checks_pass]
        fci = group[(group.algorithm == "fci") & (group.execution_status == "ok")]
        denominator = len(dag) or np.nan
        rows.append(
            {
                "regime": regime,
                "dag_runs": len(dag),
                "fci_runs": len(fci),
                "execution_error_rate": (dag.execution_status != "ok").mean() if len(dag) else np.nan,
                "reject_rate": len(dag_completed[dag_completed.gate_status != "pass"]) / denominator,
                "pass_rate": len(passing) / denominator,
                "safe_pass_rate": len(safe) / denominator,
                "unsafe_pass_rate": len(passing[~passing.safe]) / denominator,
                "accepted_mean_absolute_error": passing.absolute_ate_error.mean(),
                "accepted_sign_error_rate": passing.sign_error.mean(),
                "all_checks_pass_rate": len(all_checks) / denominator,
                "unsafe_given_all_checks_pass": (~all_checks.safe).mean() if len(all_checks) else np.nan,
                "fci_target_unresolved_rate": fci.fci_target_unresolved.mean() if len(fci) else np.nan,
                "fci_target_bidirected_rate": fci.fci_target_bidirected.mean() if len(fci) else np.nan,
                "fci_latent_neighbourhood_warning_rate": fci.fci_latent_neighbourhood_warning.mean()
                if len(fci)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def make_figure(runs: pd.DataFrame, summary: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    dag_runs = runs[(runs.execution_status == "ok") & (runs.gate_status == "pass") & (runs.algorithm != "fci")]
    for regime, group in dag_runs.groupby("regime", sort=False):
        axes[0].scatter(group.shd, group.absolute_ate_error, alpha=0.55, label=regime)
    axes[0].set_xlabel("DAG structural Hamming distance to truth")
    axes[0].set_ylabel("Absolute total-ATE error")
    axes[0].set_title("Graph recovery is not a sufficient effect-quality proxy")
    if not dag_runs.empty:
        axes[0].legend(fontsize=8)

    positions = np.arange(len(summary))
    rejected = summary.reject_rate.fillna(0.0)
    error = summary.execution_error_rate.fillna(0.0)
    axes[1].bar(positions, summary.safe_pass_rate, label="safe pass")
    axes[1].bar(positions, summary.unsafe_pass_rate, bottom=summary.safe_pass_rate, label="unsafe pass")
    axes[1].bar(positions, rejected, bottom=summary.pass_rate, label="rejected")
    axes[1].bar(positions, error, bottom=summary.pass_rate + rejected, label="execution error")
    axes[1].set_xticks(positions, summary.regime, rotation=20, ha="right")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("Fraction of DAG discovery runs")
    axes[1].set_title("DAG gate outcomes; FCI warning rates are in the summary table")
    axes[1].legend(fontsize=8)
    figure.savefig(destination, dpi=220)


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, object]] = []
    for regime_name in args.regimes:
        regime = REGIMES[regime_name]
        regime_index = list(REGIMES).index(regime_name)
        for replication in range(args.replications):
            seed = args.seed + 10_000 * regime_index + replication
            data, true_ate, truth = simulate(regime, args.n, seed)
            for algorithm_index, algorithm in enumerate(ALL_ALGORITHMS):
                for alpha_index, alpha in enumerate(args.alphas):
                    run_seed = seed + 100 * algorithm_index + alpha_index
                    base = {
                        "regime": regime.name,
                        "replication": replication,
                        "algorithm": algorithm,
                        "alpha": alpha,
                        "true_ate": true_ate,
                        "data_seed": seed,
                        "run_seed": run_seed,
                    }
                    try:
                        record = discover_one(data, regime, algorithm, alpha, truth, run_seed, args)
                    except Exception as exception:
                        record = {
                            "execution_status": f"error:{type(exception).__name__}",
                            "gate_status": "not_evaluated",
                            "estimate": np.nan,
                            "adjustment_set": "",
                            "shd": np.nan,
                            "fci_target_unresolved": False,
                            "fci_target_bidirected": False,
                            "fci_latent_neighbourhood_warning": False,
                            "placebo_estimate": np.nan,
                            "subsample_max_deviation": np.nan,
                            "e_value": np.nan,
                            "placebo_pass": False,
                            "subsample_pass": False,
                            "evalue_pass": False,
                            "all_checks_pass": False,
                            "error_message": str(exception),
                        }
                    estimate = record["estimate"]
                    error = abs(float(estimate) - true_ate) if pd.notna(estimate) else np.nan
                    record.update(
                        base,
                        absolute_ate_error=error,
                        sign_error=bool(abs(float(estimate)) > args.safe_error_pp / 100)
                        if pd.notna(estimate) and abs(true_ate) < 1e-12
                        else bool(np.sign(float(estimate)) != np.sign(true_ate)) if pd.notna(estimate) else False,
                        safe=bool(record["gate_status"] == "pass" and error <= args.safe_error_pp / 100),
                    )
                    records.append(record)
    runs = pd.DataFrame.from_records(records)
    return runs, summarize(runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=50)
    parser.add_argument("--n", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    parser.add_argument("--safe-error-pp", type=float, default=SAFE_ERROR_PP)
    parser.add_argument("--evalue-threshold", type=float, default=1.5)
    parser.add_argument("--subsamples", type=int, default=10)
    parser.add_argument("--regimes", nargs="+", choices=tuple(REGIMES), default=["identifiable", "latent_confounder", "orientation_ambiguous", "null"])
    parser.add_argument("--output-dir", type=Path, default=Path("experiment/synthetic/results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs, summary = run(args)
    runs.to_csv(args.output_dir / "known_truth_runs.csv", index=False)
    summary.to_csv(args.output_dir / "known_truth_summary.csv", index=False)
    make_figure(runs, summary, args.output_dir / "known_truth_evaluation.png")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
