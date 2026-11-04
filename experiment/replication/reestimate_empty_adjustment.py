from __future__ import annotations

import re
import shutil
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from experiment.replication import compare
from experiment.replication.run_pipeline import DAG_FAMILY, summarize

RESULTS = Path("experiment/replication/results")
ARCHIVE = RESULTS / "_pre_empty_set_fix"
DATA = {
    "web3rpg": "data.csv", "loo_web3rpg": "data.csv", "c4_web3rpg": "data.csv",
    "wow_w24": "experiment/wow/results/w24/wow_data.csv",
    "wow_w168": "experiment/wow/results/w168/wow_data.csv",
    "wow_w336": "experiment/wow/results/w336/wow_data.csv",
    "loo_wow_w336": "experiment/wow/results/w336/wow_data.csv",
    "c4_wow336": "experiment/wow/results/w336/wow_data.csv",
}
UNDIRECTED_MARKS = ("---", "o->", "<->", "o-o")


def parents_and_path(graph_text: str) -> tuple[bool, list[str], bool]:
    directed = nx.DiGraph()
    directed.add_nodes_from(["pvp", "r1"])
    directed.add_edges_from(re.findall(r"\d+\. (\S+) --> (\S+)", graph_text))
    fully_directed = not any(mark in graph_text for mark in UNDIRECTED_MARKS)
    return fully_directed, sorted(directed.predecessors("pvp")), nx.has_path(directed, "pvp", "r1")


def main() -> None:
    ARCHIVE.mkdir(exist_ok=True)
    for label, data_path in DATA.items():
        path = RESULTS / f"runs_{label}.csv"
        if not path.exists():
            continue
        archived = ARCHIVE / path.name
        if not archived.exists():
            shutil.copy(path, archived)
        runs = pd.read_csv(archived)
        data = pd.read_csv(data_path).dropna()
        risk_difference = float(data[data.pvp == 1].r1.mean() - data[data.pvp == 0].r1.mean())
        fixed = 0
        for index, row in runs.iterrows():
            if row.algorithm not in DAG_FAMILY or row.status != "ok" or pd.notna(row.effect):
                continue
            fully_directed, parents, has_path = parents_and_path(str(row.graph))
            if fully_directed and not parents and has_path:
                runs.at[index, "effect"] = risk_difference
                fixed += 1
        runs.to_csv(path, index=False)
        summarize(runs.assign(effect=pd.to_numeric(runs.effect, errors="coerce")), label).to_csv(
            RESULTS / f"pipeline_{label}.csv", index=False)
        print(f"{label:<14s} re-estimated {fixed:>2d} runs (unadjusted RD {risk_difference:+.4f})")
    compare.main()


if __name__ == "__main__":
    main()
