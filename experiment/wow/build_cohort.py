from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SLOT_MINUTES = 10
HOURS_PER_SLOT = SLOT_MINUTES / 60.0
PVP_ZONE_PATTERNS = (
    "warsong gulch",
    "arathi basin",
    "alterac valley",
    "eye of the storm",
    "strand of the ancients",
    "nagrand arena",
    "blade's edge arena",
    "blades edge arena",
    "ruins of lordaeron",
    "dalaran sewers",
    "the ring of valor",
    "circle of blood",
)

POSITIONAL_COLUMNS = (
    "dummy_1",
    "timestamp",
    "query_sequence",
    "char",
    "guild",
    "level",
    "race",
    "charclass",
    "zone",
    "dummy_10",
    "dummy_11",
)
REQUIRED = ("char", "timestamp", "level", "guild", "zone")
OUTPUT_COLUMNS = ("web3", "total_session", "time_play_level1", "total_pve_battle", "pvp", "r1")


@dataclass
class FilterLog:

    steps: list[tuple[str, int]] = field(default_factory=list)

    def record(self, label: str, count: int) -> None:
        self.steps.append((label, count))
        print(f"  {label:<52s} {count:>9,d}")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "avatars"])


def parse_lua_stream(stream, chunk_rows: int) -> pd.DataFrame:

    frames: list[pd.DataFrame] = []
    times: list[str] = []
    chars: list[str] = []
    guilds: list[str] = []
    levels: list[str] = []
    zones: list[str] = []

    def flush() -> None:
        if not times:
            return
        frames.append(
            pd.DataFrame(
                {
                    "char": pd.to_numeric(chars, errors="coerce"),
                    "timestamp": pd.to_datetime(times, format="%m/%d/%y %H:%M:%S", errors="coerce"),
                    "level": pd.to_numeric(levels, errors="coerce", downcast="integer"),
                    "guild": pd.Series(pd.to_numeric(guilds, errors="coerce")).fillna(-1).astype(np.int32),
                    "zone": pd.Categorical(zones),
                }
            ).dropna(subset=["char", "timestamp", "level"])
        )
        for buffer in (times, chars, guilds, levels, zones):
            buffer.clear()

    field_counts: dict[int, int] = {}
    for raw in stream:
        start = raw.find('"')
        if start < 0:
            continue
        end = raw.rfind('"')
        if end <= start:
            continue
        fields = raw[start + 1 : end].split(",")
        field_counts[len(fields)] = field_counts.get(len(fields), 0) + 1
        if len(fields) != 11:
            continue
        times.append(fields[1].strip())
        chars.append(fields[3].strip())
        guilds.append(fields[4].strip())
        levels.append(fields[5].strip())
        zones.append(fields[8].strip())
        if len(times) >= chunk_rows:
            flush()
    flush()

    if not frames:
        raise SystemExit("No 11-field records found. Is this really a WoWAH archive?")
    combined = pd.concat(frames, ignore_index=True)
    combined["char"] = combined["char"].astype(np.int32)
    combined["level"] = combined["level"].astype(np.int16)
    kept = len(combined)
    quoted = sum(field_counts.values())
    print(f"  quoted lines {quoted:,}; kept {kept:,} 11-field records")
    for count, total in sorted(field_counts.items()):
        if count != 11 and total > quoted * 0.001:
            print(f"  {total:,} lines had {count} fields (RoundInfo rows, or zone names with commas)")
    per_year = combined["timestamp"].dt.year.value_counts().sort_index()
    print("  records per year: " + ", ".join(f"{year}:{value:,}" for year, value in per_year.items()))
    return combined


def load_archive(path: Path, cache: Path, chunk_rows: int) -> pd.DataFrame:

    if cache.exists():
        print(f"using cached parse at {cache}")
        return pd.read_pickle(cache).sort_values(["char", "timestamp"])

    if path.is_dir():
        print(f"walking {path} for .txt rounds ...")

        def rounds():
            for file in sorted(path.rglob("*.txt")):
                with file.open("r", errors="replace") as handle:
                    yield from handle

        frame = parse_lua_stream(rounds(), chunk_rows)
    else:
        if shutil.which("bsdtar") is None:
            raise SystemExit("bsdtar not found; install libarchive or extract the archive first.")
        print(f"streaming {path} through bsdtar (several minutes) ...")
        process = subprocess.Popen(
            ["bsdtar", "-xOf", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            errors="replace", bufsize=1 << 20,
        )
        try:
            frame = parse_lua_stream(process.stdout, chunk_rows)
        finally:
            if process.stdout is not None:
                process.stdout.close()
            process.wait()
        if process.returncode not in (0, None):
            raise SystemExit(f"bsdtar exited with status {process.returncode}")

    print(f"parsed {len(frame):,} records covering {frame['char'].nunique():,} avatars")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    print(f"cached parse to {cache}")
    return frame.sort_values(["char", "timestamp"])


def load_raw(path: Path) -> pd.DataFrame:

    probe = pd.read_csv(path, nrows=5, header=None, skipinitialspace=True)
    first_row = [str(value).strip().strip('"').lower() for value in probe.iloc[0]]
    has_header = any(token in first_row for token in ("char", "avatar", "level", "zone"))

    if has_header:
        frame = pd.read_csv(path, skipinitialspace=True)
        frame.columns = [str(column).strip().strip('"').lower() for column in frame.columns]
        renames = {
            "avatar": "char",
            "avatar id": "char",
            "avatarid": "char",
            "query time": "timestamp",
            "querytime": "timestamp",
            "time": "timestamp",
            "class": "charclass",
        }
        frame = frame.rename(columns={key: value for key, value in renames.items() if key in frame.columns})
    else:
        if probe.shape[1] != len(POSITIONAL_COLUMNS):
            raise SystemExit(
                f"Expected {len(POSITIONAL_COLUMNS)} positional fields, found {probe.shape[1]}. "
                "Run with --inspect and check the extracted file layout."
            )
        frame = pd.read_csv(path, header=None, names=POSITIONAL_COLUMNS, skipinitialspace=True)

    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise SystemExit(f"Missing required columns {missing}. Columns found: {list(frame.columns)}")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    frame["level"] = pd.to_numeric(frame["level"], errors="coerce")
    frame["guild"] = pd.to_numeric(frame["guild"], errors="coerce").fillna(-1)
    frame["zone"] = frame["zone"].astype(str).str.strip()
    frame = frame.dropna(subset=["char", "timestamp", "level"])
    return frame[["char", "timestamp", "level", "guild", "zone"]].sort_values(["char", "timestamp"])


def mark_pvp_zones(frame: pd.DataFrame) -> pd.Series:
    lowered = frame["zone"].str.lower()
    matched = pd.Series(False, index=frame.index)
    for pattern in PVP_ZONE_PATTERNS:
        matched |= lowered.str.contains(pattern, regex=False, na=False)
    return matched


def derive_eligibility_level(frame: pd.DataFrame, is_pvp: pd.Series, support: float, min_rows: int = 1000) -> int:

    levels = frame.loc[is_pvp, ["zone", "level"]]
    if levels.empty:
        raise SystemExit("No PvP zones matched. Inspect the zone vocabulary with --inspect.")

    floors: dict[str, int] = {}
    for zone, group in levels.groupby("zone", observed=True):
        if len(group) < min_rows:
            continue
        histogram = group["level"].value_counts().sort_index()
        threshold = max(len(group) * support, 30)
        reached = histogram.cumsum() >= threshold
        if reached.any():
            floors[str(zone)] = int(histogram.index[reached.argmax()])
    if not floors:
        raise SystemExit(f"No PvP zone has >= {min_rows} rows; check the zone vocabulary with --inspect.")

    unlock_zone = min(floors, key=floors.get)
    print(f"  earliest PvP bracket: {unlock_zone} at level {floors[unlock_zone]} "
          f"(per-zone floors: {', '.join(f'{name} {value}' for name, value in sorted(floors.items(), key=lambda kv: kv[1]))})")
    return floors[unlock_zone]


SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES


def crawler_uptime(frame: pd.DataFrame, origin: pd.Timestamp, downtime_ratio: float) -> tuple[np.ndarray, np.ndarray]:

    slots = ((frame["timestamp"] - origin) // pd.Timedelta(minutes=SLOT_MINUTES)).astype(np.int64)
    total_slots = int(slots.max()) + 1
    counts = np.bincount(slots.to_numpy(), minlength=total_slots)

    padded = np.full(int(np.ceil(total_slots / SLOTS_PER_DAY)) * SLOTS_PER_DAY, np.nan)
    padded[:total_slots] = counts
    by_day = pd.DataFrame(padded.reshape(-1, SLOTS_PER_DAY))
    baseline = by_day.rolling(window=15, center=True, min_periods=1).median().to_numpy().ravel()[:total_slots]

    active = counts >= np.maximum(baseline * downtime_ratio, 1.0)
    return active, np.concatenate([[0], np.cumsum(active)])


def count_sessions(pre: pd.DataFrame, origin: pd.Timestamp, active_cumsum: np.ndarray, gap_slots: int) -> pd.Series:

    slots = ((pre["timestamp"] - origin) // pd.Timedelta(minutes=SLOT_MINUTES)).astype(np.int64).to_numpy()
    chars = pre["char"].to_numpy()
    observed = active_cumsum[np.clip(slots, 0, len(active_cumsum) - 1)]
    same_avatar = np.empty(len(chars), dtype=bool)
    same_avatar[0] = False
    same_avatar[1:] = chars[1:] == chars[:-1]
    gap = np.empty(len(chars), dtype=np.int64)
    gap[0] = 0
    gap[1:] = observed[1:] - observed[:-1]
    is_break = (~same_avatar) | (gap > gap_slots)
    return pd.Series(is_break, index=pre.index).groupby(pre["char"]).sum().astype(int)


def build_cohort(frame: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, FilterLog, dict]:
    log = FilterLog()
    is_pvp = mark_pvp_zones(frame)
    eligibility_level = args.eligibility_level or derive_eligibility_level(frame, is_pvp, args.eligibility_support)
    origin = frame["timestamp"].min()
    crawl_end = frame["timestamp"].max()
    active, active_cumsum = crawler_uptime(frame, origin, args.downtime_ratio)
    print(f"\nCrawl span {origin:%Y-%m-%d} to {crawl_end:%Y-%m-%d}; "
          f"PvP-eligibility level = {eligibility_level}; "
          f"crawler up in {active.mean():.1%} of slots\n")

    print("Cohort construction")
    log.record("avatars in raw crawl", frame["char"].nunique())

    first = frame.groupby("char", sort=False).agg(first_seen=("timestamp", "min"), first_level=("level", "first"))


    newborn = first[first.first_level <= args.birth_level]
    log.record(f"first observed at level <= {args.birth_level}", len(newborn))

    burn_in = origin + pd.Timedelta(days=args.burn_in_days)
    newborn = newborn[newborn.first_seen >= burn_in]
    log.record(f"first seen after {args.burn_in_days}-day burn-in", len(newborn))

    eligible = frame[frame.level >= eligibility_level].groupby("char", sort=False).timestamp.min().rename("t0")
    cohort = newborn.join(eligible, how="inner")
    log.record("reached PvP eligibility (active until t0)", len(cohort))

    treat_h, out_h = args.treatment_window_hours, args.outcome_window_hours
    cohort = cohort[cohort.t0 + pd.Timedelta(hours=treat_h + out_h) <= crawl_end]
    log.record(f"{treat_h + out_h}h of follow-up available before crawl end", len(cohort))


    start_slot = ((cohort.t0 + pd.Timedelta(hours=treat_h) - origin) // pd.Timedelta(minutes=SLOT_MINUTES)).astype(np.int64)
    end_slot = ((cohort.t0 + pd.Timedelta(hours=treat_h + out_h) - origin) // pd.Timedelta(minutes=SLOT_MINUTES)).astype(np.int64)
    limit = len(active_cumsum) - 1
    covered = active_cumsum[np.clip(end_slot, 0, limit)] - active_cumsum[np.clip(start_slot, 0, limit)]
    coverage = covered / np.maximum((end_slot - start_slot).to_numpy(), 1)


    deciles = np.percentile(coverage, [10, 25, 50, 75, 90])
    print("  outcome-window coverage deciles (p10/p25/p50/p75/p90): "
          + " ".join(f"{value:.2f}" for value in deciles))
    cohort = cohort[coverage >= args.min_outcome_coverage]
    log.record(f"outcome window >= {args.min_outcome_coverage:.0%} crawler coverage", len(cohort))

    if cohort.empty:
        raise SystemExit("No avatars survived the cohort filters; relax --burn-in-days or --min-outcome-coverage.")

    events = frame[frame["char"].isin(cohort.index)].join(cohort[["t0"]], on="char")
    events["is_pvp"] = mark_pvp_zones(events)
    since_t0 = events["timestamp"] - events["t0"]
    pre = events[since_t0 < pd.Timedelta(0)]
    treatment_window = events[(since_t0 >= pd.Timedelta(0)) & (since_t0 < pd.Timedelta(hours=treat_h))]
    outcome_window = events[
        (since_t0 >= pd.Timedelta(hours=treat_h)) & (since_t0 < pd.Timedelta(hours=treat_h + out_h))
    ]


    guild_at_t0 = pre.sort_values("timestamp").groupby("char", sort=False).guild.last()
    level1_hours = pre[pre.level <= 1].groupby("char", sort=False).size().mul(HOURS_PER_SLOT)
    pve_activity = pre[~pre.is_pvp].groupby("char", sort=False).size()
    sessions = count_sessions(pre.sort_values(["char", "timestamp"]), origin, active_cumsum, args.session_gap_slots)

    cohort = cohort.assign(
        web3=guild_at_t0.reindex(cohort.index).fillna(-1).gt(-1).astype(int),
        time_play_level1=level1_hours.reindex(cohort.index).fillna(0.0),
        total_pve_battle=pve_activity.reindex(cohort.index).fillna(0).astype(int),
        total_session=sessions.reindex(cohort.index).fillna(0).astype(int),
        pvp=cohort.index.isin(treatment_window.loc[treatment_window.is_pvp, "char"]).astype(int),
        r1=cohort.index.isin(outcome_window["char"]).astype(int),
    )


    cohort = cohort[cohort.total_session > 0]
    log.record("complete pre-t0 covariate history", len(cohort))

    metadata = {
        "source": "WoWAH (Lee et al., MMSys 2011)",
        "crawl_start": str(origin),
        "crawl_end": str(crawl_end),
        "pvp_eligibility_level": eligibility_level,
        "crawler_uptime_fraction": float(active.mean()),
        "pvp_zones_matched": sorted(frame.loc[is_pvp, "zone"].unique().tolist()),
        "column_roles": {
            "web3": "guild membership at t0 (platform/social commitment)",
            "time_play_level1": "hours observed at level 1 (onboarding friction)",
            "total_pve_battle": "samples in PvE zones before t0 (baseline progression)",
            "total_session": "distinct sessions before t0 (engagement intensity)",
            "pvp": "seen in a PvP zone within 24h after t0 (treatment)",
            "r1": "seen at all in 24-48h after t0 (outcome)",
        },
        "parameters": {
            key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()
        },
    }
    return cohort[list(OUTPUT_COLUMNS)], log, metadata


def inspect(frame: pd.DataFrame) -> None:
    is_pvp = mark_pvp_zones(frame)
    print(f"rows {len(frame):,}   avatars {frame['char'].nunique():,}")
    print(f"span {frame.timestamp.min()} to {frame.timestamp.max()}")
    print(f"levels {frame.level.min():.0f}-{frame.level.max():.0f}   "
          f"guilded rows {(frame.guild > -1).mean():.1%}")
    print(f"\nPvP zone rows: {is_pvp.sum():,} ({is_pvp.mean():.2%})")
    print("matched PvP zones:")

    counts = frame.loc[is_pvp, "zone"].value_counts()
    for zone, count in counts[counts > 0].items():
        print(f"  {zone:<32s} {count:>9,d}  min level {frame.loc[is_pvp & (frame.zone == zone), 'level'].min():.0f}")
    print("\ntop 15 zones overall (check nothing PvP is unmatched):")
    for zone, count in frame["zone"].value_counts().head(15).items():
        flag = "PvP" if any(pattern in zone.lower() for pattern in PVP_ZONE_PATTERNS) else ""
        print(f"  {zone:<32s} {count:>9,d}  {flag}")


def describe(cohort: pd.DataFrame) -> None:
    print("\nDescriptive statistics (compare with paper Table 2)")
    print(f"  n = {len(cohort):,}   treated {cohort.pvp.mean():.2%} ({int(cohort.pvp.sum()):,})   "
          f"retention {cohort.r1.mean():.2%}")
    summary = cohort.groupby("pvp").mean().T
    summary.columns = [f"pvp={value}" for value in summary.columns]
    summary.insert(0, "overall", cohort.mean())
    print(summary.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="extracted WoWAH csv/txt")
    parser.add_argument("--inspect", action="store_true", help="report format and zone vocabulary, then exit")
    parser.add_argument("--output-dir", type=Path, default=Path("experiment/wow/results"))
    parser.add_argument("--eligibility-level", type=int, default=None,
                        help="override the level derived from the data")
    parser.add_argument("--eligibility-support", type=float, default=0.001,
                        help="fraction of a zone's rows that must accumulate before a level counts as its bracket floor")
    parser.add_argument("--birth-level", type=int, default=1,
                        help="max level at first observation for an avatar to count as new")
    parser.add_argument("--burn-in-days", type=int, default=14,
                        help="ignore avatars first seen inside this window after crawl start")
    parser.add_argument("--session-gap-slots", type=int, default=3,
                        help="observed 10-minute slots of absence that end a session")
    parser.add_argument("--downtime-ratio", type=float, default=0.2,
                        help="slot counts below this fraction of the local median count as crawler downtime")
    parser.add_argument("--min-outcome-coverage", type=float, default=0.8,
                        help="minimum crawler coverage of the 24-48h outcome window")
    parser.add_argument("--match-n", type=int, default=None,
                        help="also emit a random subsample of this size, to match the paper's n")
    parser.add_argument("--treatment-window-hours", type=float, default=24.0,
                        help="length of the treatment window starting at t0")
    parser.add_argument("--outcome-window-hours", type=float, default=24.0,
                        help="length of the retention window, starting when the treatment window ends")
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--cache", type=Path, default=None,
                        help="pickle cache for the parsed archive (default: <output-dir>/wowah_raw.pkl)")
    parser.add_argument("--chunk-rows", type=int, default=2_000_000,
                        help="records buffered before each frame flush while parsing")
    args = parser.parse_args()

    print(f"reading {args.input} ...")
    if args.input.is_dir() or args.input.suffix.lower() in {".rar", ".txt"}:
        cache = args.cache or (args.output_dir / "wowah_raw.pkl")
        frame = load_archive(args.input, cache, args.chunk_rows)
    else:
        frame = load_raw(args.input)

    if args.inspect:
        inspect(frame)
        return

    cohort, log, metadata = build_cohort(frame, args)
    describe(cohort)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(args.output_dir / "wow_data.csv", index=False)
    log.to_frame().to_csv(args.output_dir / "cohort_filter_log.csv", index=False)
    metadata["n"] = len(cohort)
    (args.output_dir / "cohort_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nwrote {args.output_dir/'wow_data.csv'}  ({len(cohort):,} rows, schema identical to data.csv)")

    if args.match_n and args.match_n < len(cohort):
        matched = cohort.sample(args.match_n, random_state=args.seed)
        matched.to_csv(args.output_dir / f"wow_data_n{args.match_n}.csv", index=False)
        print(f"wrote {args.output_dir/f'wow_data_n{args.match_n}.csv'}  ({args.match_n:,} rows)")


if __name__ == "__main__":
    main()
