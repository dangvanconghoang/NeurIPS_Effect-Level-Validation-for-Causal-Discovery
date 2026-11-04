from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import experiment.replication.run_pipeline as rp

PAG_ALGORITHMS = ["gfci", "fci", "boss_fci", "grasp-fci", "fci-max", "cfci"]
COVS = ["web3", "total_session", "time_play_level1", "total_pve_battle"]


def common_support_sample(frame: pd.DataFrame) -> pd.DataFrame:
    ps = LogisticRegression(max_iter=1000).fit(frame[COVS], frame["pvp"]).predict_proba(frame[COVS])[:, 1]
    treated, control = ps[frame["pvp"] == 1], ps[frame["pvp"] == 0]
    low, high = max(treated.min(), control.min()), min(treated.max(), control.max())
    return frame[(ps >= low) & (ps <= high)][[*COVS, "pvp", "r1"]].copy()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    sample = common_support_sample(pd.read_csv(root / "data.csv"))
    tetrad = rp._tetrad()
    for_tetrad, for_dowhy = sample.copy(), sample.copy()
    for column in ("web3", "pvp", "r1"):
        for_tetrad[column] = for_tetrad[column].astype(bool)
        for_dowhy[column] = for_dowhy[column].astype(int)
    alphas = list(rp.ALPHAS)
    rows = []
    for name in PAG_ALGORITHMS:
        out = tetrad["run"](df_tetrad=for_tetrad, df_dowhy=for_dowhy, algorithms={name: rp.make_search(name)},
                            alphas=alphas, knowledge=rp.build_knowledge("C1"), bootstrap=False, dag=False)[name]
        for alpha, effect in zip(alphas, out["all_effects"]):
            rows.append({"algorithm": name, "alpha": alpha, "effect": effect,
                         "graph": str(out["graph_by_alpha"][alpha]).replace("\n", " | ")})
    result = pd.DataFrame(rows)
    path = root / "experiment/replication/results/pag_track_estimates.csv"
    result.to_csv(path, index=False)
    summary = result.groupby("algorithm", sort=False).effect.agg(defined=lambda s: int(s.notna().sum()), low="min", high="max")
    print(summary.to_string())


if __name__ == "__main__":
    main()
