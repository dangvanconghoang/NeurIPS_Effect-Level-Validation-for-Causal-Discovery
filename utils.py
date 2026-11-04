import re
import warnings
import logging
logging.getLogger("dowhy").setLevel(logging.WARNING)
warnings.simplefilter(action='ignore', category=FutureWarning)

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx
import statsmodels.api as sm

from causallearn.graph.SHD import SHD
from pytetrad.tools.TetradSearch import TetradSearch
from causallearn.graph.ArrowConfusion import ArrowConfusion
from causallearn.graph.AdjacencyConfusion import AdjacencyConfusion
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.Edge import Edge

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor

from estimate_idp import estimate_causal_effect, print_result
from dowhy import CausalModel

TAIL, ARROW, CIRCLE, NONE = 1, 2, 3, 0

EDGE_SYMBOLS = ["-->", "<->", "---", "o->", "<-o", "o-o"]
EDGE_SYM_RE = r"(-->|<->|---|o->|<-o|o-o)"

NODE_RE = r"([A-Za-z0-9_\.\-:]+)"

EDGE_PATTERN = re.compile(rf"{NODE_RE}\s*{EDGE_SYM_RE}\s*{NODE_RE}")

def parse_graph(text: str):

    if not isinstance(text, str):
        raise TypeError("parse_graph expects a string")

    edges = []
    for a, t, b in EDGE_PATTERN.findall(text):
        edges.append((a, b, t))

    if not edges:

        sample = text.strip().splitlines()[:10]
        raise ValueError(
            "No edges found in text. Expected patterns like 'A --> B' or 'A o-> B'. "
            f"First lines were: {sample}"
        )
    return edges

def pag_endpoint_matrix(nodes, edges):
    idx = {name: k for k, name in enumerate(nodes)}
    n = len(nodes)
    E = [[NONE] * n for _ in range(n)]

    def set_endpoints(a, b, end_at_a, end_at_b):
        i, j = idx[a], idx[b]
        E[i][j] = end_at_b
        E[j][i] = end_at_a

    for a, b, t in edges:
        if t == "-->":
            set_endpoints(a, b, TAIL, ARROW)
        elif t == "<->":
            set_endpoints(a, b, ARROW, ARROW)
        elif t == "---":
            set_endpoints(a, b, TAIL, TAIL)
        elif t == "o->":
            set_endpoints(a, b, CIRCLE, ARROW)
        elif t == "<-o":
            set_endpoints(a, b, ARROW, CIRCLE)
        elif t == "o-o":
            set_endpoints(a, b, CIRCLE, CIRCLE)
        else:
            raise ValueError(f"Unknown edge type: {t}")

    return pd.DataFrame(E, index=nodes, columns=nodes)

def build_from_graph(graph_text: str) -> pd.DataFrame:

    edges = parse_graph(graph_text)

    nodes = sorted({x for a, b, _ in edges for x in (a, b)})

    return pag_endpoint_matrix(nodes, edges)

    return E_df

CODE_TO_ENDPOINT = {
    0: None,
    1: Endpoint.TAIL,
    2: Endpoint.ARROW,
    3: Endpoint.CIRCLE,
}

CODE_TO_ENDPOINT = {
    1: Endpoint.TAIL,
    2: Endpoint.ARROW,
    3: Endpoint.CIRCLE,
}


CODE_TO_ENDPOINT = {
    1: Endpoint.TAIL,
    2: Endpoint.ARROW,
    3: Endpoint.CIRCLE,
}

def endpoint_df_to_generalgraph(E_df: pd.DataFrame) -> GeneralGraph:
    nodes = list(E_df.index)
    if list(E_df.columns) != nodes:
        raise ValueError("E_df must have same ordering for index and columns")

    gnodes = [GraphNode(str(n)) for n in nodes]
    g = GeneralGraph(gnodes)

    vals = E_df.values
    n = len(nodes)

    for i in range(n):
        for j in range(i + 1, n):
            e_ij = int(vals[i, j])
            e_ji = int(vals[j, i])

            if e_ij == 0 and e_ji == 0:
                continue

            if (e_ij == 0) != (e_ji == 0):
                raise ValueError(
                    f"Inconsistent edge between {nodes[i]} and {nodes[j]}: "
                    f"E[i,j]={e_ij}, E[j,i]={e_ji}"
                )

            end_at_j = CODE_TO_ENDPOINT.get(e_ij)
            end_at_i = CODE_TO_ENDPOINT.get(e_ji)
            if end_at_i is None or end_at_j is None:
                raise ValueError(
                    f"Bad endpoint codes between {nodes[i]} and {nodes[j]}: ({e_ij}, {e_ji})"
                )

            g.add_edge(Edge(gnodes[i], gnodes[j], end_at_i, end_at_j))

    return g

def to_endpoint_df(x):

    if isinstance(x, pd.DataFrame):
        return x
    if isinstance(x, str):
        return build_from_graph(x)
    raise TypeError(f"Unsupported input type: {type(x)}")

def eval_causallearn_metrics(truth, est):
    truth_E = to_endpoint_df(truth)
    est_E   = to_endpoint_df(est)


    all_nodes = sorted(set(truth_E.index) | set(est_E.index))
    truth_E = truth_E.reindex(index=all_nodes, columns=all_nodes, fill_value=0)
    est_E   = est_E.reindex(index=all_nodes, columns=all_nodes, fill_value=0)

    truth_g = endpoint_df_to_generalgraph(truth_E)
    est_g   = endpoint_df_to_generalgraph(est_E)

    arrow = ArrowConfusion(truth_g, est_g)
    adj   = AdjacencyConfusion(truth_g, est_g)
    shd   = SHD(truth_g, est_g).get_shd()

    return {
        "arrow_precision": arrow.get_arrows_precision(),
        "arrow_recall": arrow.get_arrows_recall(),
        "arrows_tp": arrow.get_arrows_tp(),
        "arrows_fp": arrow.get_arrows_fp(),
        "arrows_fn": arrow.get_arrows_fn(),
        "adj_precision": adj.get_adj_precision(),
        "adj_recall": adj.get_adj_recall(),
        "adj_tp": adj.get_adj_tp(),
        "adj_fp": adj.get_adj_fp(),
        "adj_fn": adj.get_adj_fn(),
        "shd": shd,
    }

def eval_causallearn_df(df, algorithms,domain_knowledge):
  df_metrics = pd.DataFrame()
  for algo_name, algo_func in algorithms.items():
    search = TetradSearch(df)
    search.set_verbose(False)
    search.use_degenerate_gaussian_score()
    search.use_degenerate_gaussian_test()

    algo_func(search)

    alg_dag = str(search.get_string())


    alg_dag = build_from_graph(alg_dag)
    metrics = eval_causallearn_metrics(domain_knowledge, alg_dag)


    df_metrics[algo_name] = pd.Series(metrics)
  return df_metrics

def check_ps_overlap(df, ps_col='propensity_score', treat_col='pvp',covs=['web3','total_session','time_play_level1','total_pve_battle']):
    df['T'] = df[treat_col].astype(int)
    ps = df[ps_col].astype(float)
    T = df['T'].astype(int)


    treated_ps = ps[T == 1]
    control_ps = ps[T == 0]

    t_min, t_max = treated_ps.min(), treated_ps.max()
    c_min, c_max = control_ps.min(), control_ps.max()

    cs_low  = max(t_min, c_min)
    cs_high = min(t_max, c_max)

    outside_common_support = ((ps < cs_low) | (ps > cs_high)).mean()

    print("Propensity score range:")
    print(f"  Treated: min={t_min:.6f}, max={t_max:.6f}")
    print(f"  Control: min={c_min:.6f}, max={c_max:.6f}")
    print(f"Common support interval: [{cs_low:.6f}, {cs_high:.6f}]")
    print(f"% outside common support (overall): {outside_common_support*100:.2f}%")
    print(f"% outside (treated): {(((treated_ps < cs_low) | (treated_ps > cs_high)).mean()*100):.2f}%")
    print(f"% outside (control): {(((control_ps < cs_low) | (control_ps > cs_high)).mean()*100):.2f}%")

    df['in_common_support'] = ((ps >= cs_low) & (ps <= cs_high)).astype(int)
    print(f"% trimmed by common support: {(1-df['in_common_support'].mean())*100:.2f}%")

    alpha = 0.01
    df['in_alpha_trim'] = ((ps >= alpha) & (ps <= 1-alpha)).astype(int)
    print(f"% trimmed by alpha={alpha:.2%}: {(1-df['in_alpha_trim'].mean())*100:.2f}%")


    p_treat = T.mean()
    eps = 1e-9
    ps_clip = ps.clip(eps, 1-eps)

    sw = np.where(T==1, p_treat/ps_clip, (1-p_treat)/(1-ps_clip))
    df['w_ipw'] = sw

    def ess(w):
        w = np.asarray(w, dtype=float)
        return (w.sum()**2) / (np.sum(w**2) + 1e-18)

    print("ESS (stabilized IPW):")
    print(f"  Overall ESS: {ess(sw):.2f} / N={len(df)}")
    print(f"  Treated  ESS: {ess(sw[T==1]):.2f} / N_t={int((T==1).sum())}")
    print(f"  Control  ESS: {ess(sw[T==0]):.2f} / N_c={int((T==0).sum())}")


    def weighted_mean(x, w):
        x = np.asarray(x, dtype=float); w = np.asarray(w, dtype=float)
        return np.sum(w*x) / (np.sum(w) + 1e-18)

    def weighted_var(x, w):
        x = np.asarray(x, dtype=float); w = np.asarray(w, dtype=float)
        mu = weighted_mean(x, w)
        return np.sum(w*(x-mu)**2) / (np.sum(w) + 1e-18)

    def smd_unweighted(df, cov, tcol='T'):
        x1 = df.loc[df[tcol]==1, cov].astype(float)
        x0 = df.loc[df[tcol]==0, cov].astype(float)
        m1, m0 = x1.mean(), x0.mean()
        v1, v0 = x1.var(ddof=1), x0.var(ddof=1)
        pooled_sd = np.sqrt((v1 + v0)/2.0)
        return (m1 - m0) / (pooled_sd + 1e-18)

    def smd_weighted(df, cov, tcol='T', wcol='w_ipw'):
        x1 = df.loc[df[tcol]==1, cov].astype(float).to_numpy()
        x0 = df.loc[df[tcol]==0, cov].astype(float).to_numpy()
        w1 = df.loc[df[tcol]==1, wcol].astype(float).to_numpy()
        w0 = df.loc[df[tcol]==0, wcol].astype(float).to_numpy()

        m1, m0 = weighted_mean(x1, w1), weighted_mean(x0, w0)
        v1, v0 = weighted_var(x1, w1), weighted_var(x0, w0)
        pooled_sd = np.sqrt((v1 + v0)/2.0)
        return (m1 - m0) / (pooled_sd + 1e-18)

    rows = []
    for c in covs:
        rows.append({
            "covariate": c,
            "SMD_pre": smd_unweighted(df, c),
            "SMD_post_IPW": smd_weighted(df, c)
        })

    balance = pd.DataFrame(rows)
    balance["|SMD_pre|"] = balance["SMD_pre"].abs()
    balance["|SMD_post_IPW|"] = balance["SMD_post_IPW"].abs()

    print("\nBalance table (SMD):")
    print(balance.sort_values("|SMD_pre|", ascending=False).to_string(index=False, float_format=lambda x: f"{x: .3f}"))

def convert_to_percentage(value_dictionary):
    total_absolute_sum = np.sum([abs(v) for v in value_dictionary.values()])
    return {k: abs(v) / total_absolute_sum * 100 for k, v in value_dictionary.items()}

def evalue_from_rr(rr: float) -> float:

    if rr is None or np.isnan(rr) or rr <= 0:
        return np.nan
    rr_use = rr if rr >= 1 else 1.0/rr
    return rr_use + np.sqrt(rr_use * (rr_use - 1.0))

def evalue_point_and_ci(rr_hat: float, rr_ci_low: float, rr_ci_high: float):

    e_point = evalue_from_rr(rr_hat)

    if rr_hat >= 1:

        e_ci = evalue_from_rr(rr_ci_low) if rr_ci_low > 1 else 1.0
    else:


        e_ci = evalue_from_rr(rr_ci_high) if rr_ci_high < 1 else 1.0

    return e_point, e_ci

def build_graph_dag_from_string(s: str) -> nx.DiGraph:
    G = nx.DiGraph()

    for raw_line in str(s).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        line = re.sub(r"^\s*\d+\.\s*", "", line)

        if "o->" in line or "<->" in line or "o-o" in line or "---" in line:
            continue

        if "-->" in line:
            u, v = map(str.strip, line.split("-->", 1))
            G.add_edge(u, v)

    return G

DEFAULT_SEED = 20260725


def canonicalize_backdoor_set(identified_estimand, graph, treatment):

    candidates = {
        tuple(sorted(variables))
        for key, variables in (identified_estimand.backdoor_variables or {}).items()
        if key != "backdoor"
    }
    if not candidates:
        return list(identified_estimand.get_backdoor_variables())
    treatment_parents = set(graph.predecessors(treatment)) if treatment in graph else set()
    canonical = list(min(
        candidates,
        key=lambda variables: (len(variables), bool(set(variables) & treatment_parents), variables),
    ))
    identified_estimand.backdoor_variables["backdoor"] = canonical
    return canonical


def estimate_effect_from_dag_string(df, fixed_dag_string,
                                   treatment="pvp",
                                   outcome="r1",
                                   bootstrap=False,
                                   seed=DEFAULT_SEED):

    G = build_graph_dag_from_string(fixed_dag_string)
    df[['web3','pvp','r1']] = df[['web3','pvp','r1']].astype(int)

    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=outcome,
        graph=G,
        missing_nodes_as_confounders=True
    )

    identified_estimand = model.identify_effect()


    if identified_estimand.no_directed_path:
        return {
            "graph": G,
            "identified_estimand": identified_estimand,
            "estimate_obj": None,
            "value": None,
            "confidence_intervals": np.nan,
        }

    backdoor_variables = canonicalize_backdoor_set(identified_estimand, G, treatment)


    if len(backdoor_variables) == 0:
        treated = df[treatment] == 1
        value = float(df.loc[treated, outcome].mean() - df.loc[~treated, outcome].mean())
        return {
            "graph": G,
            "identified_estimand": identified_estimand,
            "estimate_obj": None,
            "value": value,
            "confidence_intervals": np.nan,
        }

    estimate = model.estimate_effect(
        identified_estimand,
        control_value=0, treatment_value=1,
        target_units="ate",
        method_name="backdoor.econml.dr.DRLearner",
        effect_modifiers=[],
        method_params={
            "init_params": {
                "model_propensity": LogisticRegression(max_iter=2000, random_state=seed),
                "model_regression": HistGradientBoostingRegressor(random_state=seed),
                "random_state": seed,
            },
            "fit_params": {}
    }
    )

    ci = None

    if bootstrap == True:
        ci = estimate.get_confidence_intervals()
    else:
        ci = np.nan

    return {
        "graph": G,
        "identified_estimand": identified_estimand,
        "estimate_obj": estimate,
        "value": estimate.value,
        "confidence_intervals": ci
    }


def _tetrad_params():

    from edu.cmu.tetrad.util import Params
    return Params

def estimate_effect_many_alg(
    df_tetrad,
    df_dowhy,
    algorithms,
    alphas,
    knowledge,
    bootstrap=False,
    dag=True
):
    out = {}

    for algo_name, algo_func in algorithms.items():
        effects = []
        ci = []
        graph_by_alpha = {}

        print(f"Estimating effects using algorithm: {algo_name}")

        for alpha in alphas:


            search = TetradSearch(df_tetrad)
            search.set_verbose(False)
            search.use_degenerate_gaussian_score()
            search.use_degenerate_gaussian_test()
            search.params.set("alpha",alpha)


            search.params.set(_tetrad_params().SEED, DEFAULT_SEED)

            search.knowledge = knowledge

            algo_func(search)

            fixed_dag = search.get_string()

            graph_by_alpha[alpha] = fixed_dag

            fixed_dag=str(fixed_dag)

            try:
                if 'o->' in fixed_dag or '<->' in fixed_dag or 'o-o' in fixed_dag or '---' in fixed_dag:
                    if dag == True:
                        effects.append(np.nan)
                        ci.append(np.nan)
                    else:
                        res = estimate_causal_effect(df_dowhy, fixed_dag, treatment='pvp', outcome='r1',discretize=True,n_bins=4,  smoothing=0.001  )
                        effects.append(res['ace'])
                        if bootstrap == True:

                            ci.append(np.nan)
                        else:
                            ci.append(np.nan)
                else:
                    res = estimate_effect_from_dag_string(df_dowhy, fixed_dag,bootstrap=bootstrap)
                    effects.append(res["value"] if res["value"] != 0 else np.nan)
                    if bootstrap == True:
                        ci.append(res["confidence_intervals"])
                    else:
                        ci.append(np.nan)

            except Exception as e:
                print(f"Error when estimating for alpha {alpha}: {e}")
                effects.append(np.nan)
                ci.append(np.nan)


        out[algo_name] = {
            "all_effects": effects,
            "all_ci": ci,
            "graph_by_alpha": graph_by_alpha,
        }

    return out

def plot_effect_vs_alpha_discrete(results, alphas):
    x = np.arange(len(alphas))

    plt.figure()

    for algo, res in results.items():
        y = np.array(res["all_effects"], dtype=float)

        if len(y) != len(alphas):
            raise ValueError(f"{algo}: alpha and effect not match")

        plt.plot(x, y, marker="o", label=algo)

    plt.xticks(x, [str(a) for a in alphas])
    plt.xlabel("alpha")
    plt.ylabel("Estimated Effect")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def nx_from_tetrad_dag_string(dag_string):
    s = str(dag_string)

    m_nodes = re.search(r"Graph Nodes:\s*(.*?)\s*Graph Edges:", s, flags=re.S)
    if not m_nodes:
        raise ValueError("can not parse Graph Nodes/Edges")

    nodes_raw = m_nodes.group(1).strip()
    nodes = []
    for line in nodes_raw.splitlines():
        line = line.strip()
        if not line:
            continue

        nodes.extend([x.strip() for x in line.split(";") if x.strip()])

    m_edges = re.search(r"Graph Edges:\s*(.*)$", s, flags=re.S)
    edges_raw = (m_edges.group(1).strip() if m_edges else "")
    edges = []
    for line in edges_raw.splitlines():
        line = line.strip()
        if not line:
            continue

        m = re.search(r"\d+\.\s*([^\s]+)\s*-->\s*([^\s]+)", line)
        if m:
            edges.append((m.group(1), m.group(2)))

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    return G
