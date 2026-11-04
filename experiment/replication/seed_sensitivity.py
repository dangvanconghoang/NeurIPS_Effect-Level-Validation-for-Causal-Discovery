from pathlib import Path
import numpy as np, pandas as pd
import experiment.replication.run_pipeline as rp
from utils import estimate_effect_from_dag_string

SEEDS = range(20260725, 20260725 + 30)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    runs = pd.read_csv(root / "experiment/replication/results/runs_web3rpg.csv")
    graph = runs[(runs.constraint == "C3") & (runs.algorithm == "pc") & (runs.alpha == 0.05)].iloc[0].graph.replace(" | ", "\n")
    rp._tetrad()
    _, frame = rp.load(root / "data.csv")
    rows = [{"seed": s, "effect": float(estimate_effect_from_dag_string(frame, graph, bootstrap=False, seed=s)["value"])} for s in SEEDS]
    out = pd.DataFrame(rows)
    out.to_csv(root / "experiment/replication/results/seed_sensitivity.csv", index=False)
    spread = out.effect.max() - out.effect.min()
    print(f"seeds={len(out)} mean={out.effect.mean():.4f} sd={out.effect.std():.4f} range={spread*100:.2f} pp "
          f"(min {out.effect.min():.4f}, max {out.effect.max():.4f})")


if __name__ == "__main__":
    main()
