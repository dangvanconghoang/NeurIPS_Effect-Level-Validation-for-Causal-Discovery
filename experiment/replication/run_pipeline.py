from __future__ import annotations

import os

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

os.environ.setdefault("PYTHONHASHSEED", "0")

import argparse
import json
import subprocess
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BINARY = ("web3", "pvp", "r1")
COVARIATES = ("total_session", "time_play_level1", "total_pve_battle")
ALPHAS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.2)
ESTIMATOR_SEED = 20260725
ALGORITHM_NAMES = (
    "pc", "gfci", "fci", "boss_fci", "grasp-fci", "grasp", "fci-max", "cfci", "boss",
)
DAG_FAMILY = {"pc", "grasp", "boss"}
LADDER = ("C0", "C1", "C2", "C3", "C4",
          "LOO-temporal", "LOO-platform", "LOO-measurement", "LOO-semantic")

_TETRAD: dict[str, object] = {}


def _tetrad():

    if not _TETRAD:
        sys.path.insert(0, str(REPO_ROOT))
        from utils import estimate_effect_many_alg

        import edu.cmu.tetrad.data as td

        _TETRAD["run"] = estimate_effect_many_alg
        _TETRAD["td"] = td
    return _TETRAD

CONSTRAINT_GROUPS = ("temporal", "platform", "measurement", "semantic")

TREATMENT_CLOSURE = "treatment_closure"
LADDER_GROUPS = {
    "C0": ("temporal",),
    "C1": ("temporal", "platform"),
    "C2": ("temporal", "platform", "measurement"),
    "C3": CONSTRAINT_GROUPS,
    "C4": CONSTRAINT_GROUPS + (TREATMENT_CLOSURE,),
}


def apply_group(knowledge, group: str) -> None:
    if group == "temporal":
        for variable in (*COVARIATES, "pvp", "web3"):
            knowledge.setForbidden("r1", variable)
    elif group == "platform":
        for variable in (*COVARIATES, "pvp"):
            knowledge.setForbidden(variable, "web3")
    elif group == "measurement":
        knowledge.setRequired("total_pve_battle", "total_session")
    elif group == "semantic":
        knowledge.setForbidden("pvp", "time_play_level1")
    elif group == TREATMENT_CLOSURE:
        for variable in COVARIATES:
            knowledge.setForbidden("pvp", variable)
    else:
        raise ValueError(group)


def build_knowledge(level: str):

    td = _tetrad()["td"]
    knowledge = td.Knowledge()
    if level in LADDER_GROUPS:
        groups = LADDER_GROUPS[level]
    elif level.startswith("LOO-"):
        dropped = level[4:]
        if dropped not in CONSTRAINT_GROUPS:
            raise ValueError(f"unknown constraint group {dropped!r}")
        groups = tuple(g for g in CONSTRAINT_GROUPS if g != dropped)
    else:
        raise ValueError(f"unknown level {level!r}")
    for group in groups:
        apply_group(knowledge, group)
    return knowledge


def make_search(name: str):
    return {
        "pc": lambda s: s.run_pc(),
        "gfci": lambda s: s.run_gfci(),
        "fci": lambda s: s.run_fci(),
        "boss_fci": lambda s: s.run_boss_fci(),
        "grasp-fci": lambda s: s.run_grasp_fci(),
        "grasp": lambda s: s.run_grasp(),
        "fci-max": lambda s: s.run_fci_max(),
        "cfci": lambda s: s.run_cfci(),
        "boss": lambda s: s.run_boss(),
    }[name]


RESULT_MARKER = "##RESULT##"
ITERATION_CAP_WARNING = "BOSS hit its iteration cap"


def run_task_inprocess(level: str, algorithm: str, alpha: float, csv_path: str) -> dict:

    started = time.time()
    record = {
        "constraint": level, "algorithm": algorithm, "alpha": alpha,
        "effect": None, "status": "ok", "graph": "", "seconds": None,
        "seed": ESTIMATOR_SEED,
    }
    try:
        run = _tetrad()["run"]
        for_tetrad, for_dowhy = load(Path(csv_path))
        results = run(
            df_tetrad=for_tetrad, df_dowhy=for_dowhy,
            algorithms={algorithm: make_search(algorithm)}, alphas=[alpha],
            knowledge=build_knowledge(level), bootstrap=False, dag=True,
        )
        payload = results[algorithm]
        value = payload["all_effects"][0]
        record["effect"] = float(value) if value is not None and np.isfinite(value) else None
        record["graph"] = str(payload["graph_by_alpha"][alpha]).replace("\n", " | ")
    except Exception as error:
        record["status"] = f"error:{type(error).__name__}"
    record["seconds"] = round(time.time() - started, 2)
    return record


NONTERMINATING: set[tuple[str, str]] = set()


def run_task(task: tuple[str, str, float, str, float]) -> dict:

    level, algorithm, alpha, csv_path, _ = task
    return run_task_inprocess(level, algorithm, alpha, csv_path)


def run_task_isolated(task: tuple[str, str, float, str, float]) -> dict:

    level, algorithm, alpha, csv_path, timeout_s = task
    command = [
        sys.executable, "-m", "experiment.replication.run_pipeline",
        "--worker-task", json.dumps([level, algorithm, alpha, csv_path]),
    ]
    started = time.time()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=str(REPO_ROOT),
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return {
            "constraint": level, "algorithm": algorithm, "alpha": alpha,
            "effect": None, "status": f"timeout>{timeout_s:g}s", "graph": "",
            "seconds": round(time.time() - started, 2), "seed": ESTIMATOR_SEED,
        }
    for line in stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            record = json.loads(line[len(RESULT_MARKER):])
            if ITERATION_CAP_WARNING in stdout or ITERATION_CAP_WARNING in stderr:
                record["effect"] = None
                record["status"] = "nonconverged:iteration_cap"
            return record
    return {
        "constraint": level, "algorithm": algorithm, "alpha": alpha,
        "effect": None, "status": f"error:no_result(rc={process.returncode})", "graph": "",
        "seconds": round(time.time() - started, 2), "seed": ESTIMATOR_SEED,
    }


def load(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(path)
    missing = [column for column in (*BINARY, *COVARIATES) if column not in frame.columns]
    if missing:
        raise SystemExit(f"{path} is missing {missing}; expected the data.csv schema.")
    frame = frame[[*BINARY, *COVARIATES]].dropna()
    for_dowhy = frame.copy()
    for column in BINARY:
        for_dowhy[column] = for_dowhy[column].astype(int)
    for_tetrad = frame.copy()
    for column in BINARY:
        for_tetrad[column] = for_tetrad[column].astype(bool)
    return for_tetrad, for_dowhy


def summarize(runs: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for (level, algorithm), group in runs.groupby(["constraint", "algorithm"], sort=False):
        defined = group.loc[group.status == "ok", "effect"].dropna()
        rows.append({
            "dataset": label, "constraint": level, "algorithm": algorithm,
            "family": "DAG" if algorithm in DAG_FAMILY else "PAG/FCI",
            "runs": len(group), "identifiable": len(defined),
            "identifiable_rate": len(defined) / len(group) if len(group) else np.nan,
            "mean_ate": defined.mean() if len(defined) else np.nan,
            "sd_ate": defined.std(ddof=0) if len(defined) else np.nan,
            "nonconverged": int(
                group.status.astype(str).str.startswith(("timeout", "nonconverged")).sum()
            ),
            "errors": int(group.status.str.startswith("error").sum()),
            "median_seconds": group.seconds.median(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--label", default=None, help="dataset name recorded in the output")
    parser.add_argument("--levels", nargs="+", default=["C0", "C1", "C2", "C3"], choices=list(LADDER))
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHM_NAMES), choices=list(ALGORITHM_NAMES))
    parser.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    parser.add_argument("--workers", type=int, default=6,
                        help="process pool size; 6 leaves headroom on an 8-core M2")
    parser.add_argument("--isolate", action="store_true",
                        help="one killable process per task; required for levels with a setRequired edge")
    parser.add_argument("--task-timeout", type=float, default=600,
                        help="seconds before a single (algorithm, alpha) run is abandoned")
    parser.add_argument("--output-dir", type=Path, default=Path("experiment/replication/results"))
    parser.add_argument("--worker-task", default=None,
                        help="internal: JSON [level, algorithm, alpha, csv] for a single-task child")
    args = parser.parse_args()

    if args.worker_task:
        level, algorithm, alpha, csv_path = json.loads(args.worker_task)
        print(RESULT_MARKER + json.dumps(run_task_inprocess(level, algorithm, alpha, csv_path)), flush=True)
        return

    if args.input is None or args.label is None:
        parser.error("--input and --label are required")
    _, preview = load(args.input)
    print(f"{args.label}: n={len(preview):,}  treated={preview.pvp.mean():.2%}  outcome={preview.r1.mean():.2%}",
          flush=True)

    tasks, records = [], []
    for level in args.levels:
        for algorithm in args.algorithms:
            for alpha in args.alphas:
                if (algorithm, level) in NONTERMINATING:
                    records.append({
                        "constraint": level, "algorithm": algorithm, "alpha": alpha,
                        "effect": None, "status": "nonterminating", "graph": "", "seconds": 0.0,
                        "seed": ESTIMATOR_SEED,
                    })
                    continue
                tasks.append((level, algorithm, alpha, str(args.input), args.task_timeout))
    if records:
        print(f"{len(records)} tasks skipped as non-terminating: "
              + ", ".join(sorted({f"{a} at {c}" for a, c in NONTERMINATING})), flush=True)
    print(f"{len(tasks)} tasks over {args.workers} workers", flush=True)


    args.output_dir.mkdir(parents=True, exist_ok=True)
    partial = args.output_dir / f"runs_{args.label}.csv"
    pd.DataFrame(records if records else [], columns=[
        "constraint", "algorithm", "alpha", "effect", "status", "graph", "seconds", "seed",
    ]).to_csv(partial, index=False)

    started = time.time()
    if args.isolate:
        pool_cls, pool_kwargs, worker = ThreadPoolExecutor, {}, run_task_isolated
    else:
        pool_cls = ProcessPoolExecutor
        pool_kwargs = {"mp_context": mp.get_context("spawn")}
        worker = run_task
    with pool_cls(max_workers=args.workers, **pool_kwargs) as pool:
        futures = {pool.submit(worker, task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            pd.DataFrame([record]).to_csv(partial, mode="a", header=False, index=False)
            flag = "" if record["status"] == "ok" else f"  [{record['status']}]"
            effect = record["effect"]
            print(f"  {done:>3d}/{len(tasks)}  {record['constraint']} {record['algorithm']:<10s} "
                  f"a={record['alpha']:<6g} {record['seconds']:>7.1f}s  "
                  f"effect={effect if effect is not None else 'n/a'}{flag}", flush=True)

    runs = pd.DataFrame(records).sort_values(["constraint", "algorithm", "alpha"])
    runs["effect"] = pd.to_numeric(runs["effect"], errors="coerce")
    runs["dataset"] = args.label
    table = summarize(runs, args.label)

    runs.to_csv(args.output_dir / f"runs_{args.label}.csv", index=False)
    table.to_csv(args.output_dir / f"pipeline_{args.label}.csv", index=False)

    print(f"\n=== {args.label}: by constraint level ===")
    overall = runs.groupby("constraint").apply(
        lambda group: pd.Series({
            "runs": len(group),
            "identifiable_rate": (group.status.eq("ok") & group.effect.notna()).mean(),
            "mean_ate": group.effect.where(group.status.eq("ok")).mean(),
            "sd_ate": group.effect.where(group.status.eq("ok")).std(ddof=0),
            "nonconverged": int(
                group.status.astype(str).str.startswith(("timeout", "nonconverged")).sum()
            ),
        }),
        include_groups=False,
    )
    print(overall.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nelapsed {time.time() - started:.0f}s -> {args.output_dir}/pipeline_{args.label}.csv")


if __name__ == "__main__":
    main()
