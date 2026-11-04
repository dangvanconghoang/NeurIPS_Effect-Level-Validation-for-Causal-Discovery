import warnings, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, networkx as nx, statsmodels.api as sm
from scipy.stats import norm
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from dowhy import CausalModel
SEED = 20260725; np.random.seed(SEED)
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
df = pd.read_csv(REPO / "data.csv")
covs = ['web3','total_session','time_play_level1','total_pve_battle']
df['ps'] = LogisticRegression(max_iter=1000).fit(df[covs], df['pvp']).predict_proba(df[covs])[:,1]
lo = max(df.ps[df.pvp==1].min(), df.ps[df.pvp==0].min()); hi = min(df.ps[df.pvp==1].max(), df.ps[df.pvp==0].max())
d1 = df[(df.ps>=lo)&(df.ps<=hi)][['web3','pvp','r1','total_session','time_play_level1','total_pve_battle']].copy()
print("n", len(d1), flush=True)
def graph(adj):
    G = nx.DiGraph(); G.add_nodes_from(d1.columns)
    for c in covs:
        G.add_edge(c,'r1')
        if c in adj: G.add_edge(c,'pvp')
    G.add_edge('pvp','r1'); return G
def fit(adj, refute=False):
    model = CausalModel(data=d1.copy(), treatment='pvp', outcome='r1', graph=graph(adj))
    est = model.identify_effect(); bd = sorted(est.get_backdoor_variables())
    assert bd == sorted(adj), (bd, adj)
    out = {"set": bd}
    dr = model.estimate_effect(est, control_value=0, treatment_value=1, target_units="ate", method_name="backdoor.econml.dr.DRLearner",
        effect_modifiers=[], confidence_intervals=True,
        method_params={"init_params": {"model_propensity": LogisticRegression(max_iter=2000, random_state=SEED),
                                       "model_regression": HistGradientBoostingRegressor(random_state=SEED), "random_state": SEED}, "fit_params": {}})
    ci = np.array(dr.get_confidence_intervals()).ravel()
    out["DR"] = float(dr.value); out["DR_ci"] = [float(ci[0]), float(ci[1])]
    out["REG"] = float(model.estimate_effect(est, control_value=0, treatment_value=1, method_name="backdoor.generalized_linear_model",
        effect_modifiers=[], method_params={"fit_method":"statsmodels","glm_family":sm.families.Binomial()}).value)
    out["IPW"] = float(model.estimate_effect(est, control_value=0, treatment_value=1, method_name="backdoor.propensity_score_weighting",
        method_params={"weighting_scheme":"ips_weight"}).value)
    print(json.dumps(out), flush=True)
    if refute:
        pl = model.refute_estimate(est, dr, method_name="placebo_treatment_refuter", placebo_type="permute", num_simulations=100, random_state=SEED)
        print("PLACEBO", str(pl).replace("\n"," | "), flush=True)
        for f in [0.1,0.5,0.8,0.9]:
            r = model.refute_estimate(est, dr, method_name="data_subset_refuter", subset_fraction=f, num_simulations=100, random_state=SEED)
            print("SUBSET", f, str(r).replace("\n"," | "), flush=True)
def aipw(adj, learner):

    X = d1[adj].to_numpy(float); t = d1.pvp.to_numpy(float); y = d1.r1.to_numpy(float)
    base = LogisticRegression(max_iter=2000) if learner == "logistic" else HistGradientBoostingClassifier(random_state=SEED)
    e = np.zeros(len(d1)); mu = {0: np.zeros(len(d1)), 1: np.zeros(len(d1))}
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        e[te] = clone(base).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
        for a in (0, 1):
            idx = tr[t[tr] == a]
            mu[a][te] = clone(base).fit(X[idx], y[idx]).predict_proba(X[te])[:, 1]
    e = np.clip(e, 0.01, 0.99)
    psi = mu[1] - mu[0] + t * (y - mu[1]) / e - (1 - t) * (y - mu[0]) / (1 - e)
    tau, se = psi.mean(), psi.std(ddof=1) / np.sqrt(len(psi))
    return {"AIPW_" + learner: float(tau), "se": float(se), "p": float(2 * (1 - norm.cdf(abs(tau / se))))}
fit(['web3'], refute=True)
fit(['web3','total_pve_battle'])
fit(['web3','total_pve_battle','total_session'])
fit(['web3','total_pve_battle','total_session','time_play_level1'])
for adj in (['web3'], ['web3','total_pve_battle'], ['web3','total_pve_battle','total_session'], covs):
    for learner in ("logistic", "gbm"):
        print("AIPW", sorted(adj), json.dumps(aipw(adj, learner)), flush=True)
print("DONE", flush=True)
