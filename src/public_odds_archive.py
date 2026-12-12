"""Importer for the public NCAAM historical odds CSV archive.

The archive contains timestamped bookmaker quotes, not an explicit final-close
flag. We therefore select each bookmaker's latest quote at or before tipoff
and label the result latest_pregame rather than claiming it is a confirmed close.
"""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "event_id", "commence_time", "home_team_canonical",
    "away_team_canonical", "bookmaker", "spread", "total", "timestamp",
}


def load_public_odds_archive(source):
    """Normalize the public canonical CSV into the market-backtest schema.

    Selection is performed independently for each event/bookmaker pair:
    retain the latest timestamp not later than scheduled tipoff. A row must
    have both full-game spread and total because the shared market comparator
    evaluates both markets on the same matched sample.
    """
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    else:
        path = Path(source)
        raw = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(
            "Public odds archive missing columns: " + ", ".join(sorted(missing))
        )

    d = raw.copy()
    d["commence_time"] = pd.to_datetime(d["commence_time"], utc=True, errors="coerce")
    d["captured_at"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
    d["home_spread"] = pd.to_numeric(d["spread"], errors="coerce")
    d["total"] = pd.to_numeric(d["total"], errors="coerce")
    d["home_moneyline"] = pd.to_numeric(
        d.get("moneyline_home_price", pd.Series(index=d.index, dtype=float)),
        errors="coerce",
    )
    d["away_moneyline"] = pd.to_numeric(
        d.get("moneyline_away_price", pd.Series(index=d.index, dtype=float)),
        errors="coerce",
    )
    d["provider"] = d["bookmaker_title"].fillna(d["bookmaker"]).astype(str) if "bookmaker_title" in d else d["bookmaker"].astype(str)

    d = d.dropna(subset=[
        "event_id", "commence_time", "captured_at", "home_spread", "total",
        "home_team_canonical", "away_team_canonical", "bookmaker",
    ])
    # Never let a post-tip quote masquerade as a pregame or closing line.
    d = d[d["captured_at"] <= d["commence_time"]].copy()
    if d.empty:
        raise ValueError("No valid pregame spread/total rows in public odds archive.")

    d["event_id"] = d["event_id"].astype(str)
    d = d.sort_values(["event_id", "bookmaker", "captured_at"])
    d = d.drop_duplicates(["event_id", "bookmaker"], keep="last")

    if "game_date" in d:
        local_dates = pd.to_datetime(d["game_date"], errors="coerce")
        d["date"] = local_dates.dt.normalize()
        d["date"] = d["date"].fillna(d["commence_time"].dt.tz_convert(None).dt.normalize())
    else:
        d["date"] = d["commence_time"].dt.tz_convert(None).dt.normalize()
    d["home"] = d["home_team_canonical"].astype(str)
    d["away"] = d["away_team_canonical"].astype(str)
    d["snapshot_type"] = "latest_pregame"
    d["market_source"] = "JDSB123/ncaam-historical-data"

    out = d[[
        "date", "home", "away", "home_spread", "total",
        "home_moneyline", "away_moneyline", "provider", "captured_at",
        "snapshot_type", "market_source",
    ]].copy()
    if out.empty:
        raise ValueError("No usable latest-pregame quotes remain after normalization.")
    return out


def _team_key(value):
    import re
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def load_public_team_aliases(archive_source, aliases_source):
    """Build a conservative ESPN-name -> odds-archive-canonical-name map.

    The source alias dictionary maps many ESPN display-name variants to an
    intermediate canonical label. A bridge learned from the odds archive's
    own full-name/canonical-name pairs translates those labels into the odds
    file's canonical namespace. Ambiguous bridges are intentionally omitted.
    """
    if isinstance(archive_source, pd.DataFrame):
        archive = archive_source.copy()
    else:
        archive = pd.read_csv(
            archive_source,
            usecols=[
                "home_team", "away_team",
                "home_team_canonical", "away_team_canonical",
            ],
        )
    if isinstance(aliases_source, dict):
        aliases = aliases_source
    else:
        with Path(aliases_source).open("r", encoding="utf-8") as handle:
            aliases = json.load(handle)
    required = {
        "home_team", "away_team",
        "home_team_canonical", "away_team_canonical",
    }
    missing = required - set(archive.columns)
    if missing:
        raise ValueError("Archive team map missing columns: " + ", ".join(sorted(missing)))

    bridge = defaultdict(set)
    for side in ("home", "away"):
        full_col = f"{side}_team"
        canonical_col = f"{side}_team_canonical"
        pairs = archive[[full_col, canonical_col]].dropna().drop_duplicates()
        for full_name, canonical_name in pairs.itertuples(index=False, name=None):
            intermediate = aliases.get(str(full_name).strip().lower())
            if intermediate:
                bridge[_team_key(intermediate)].add(str(canonical_name))

    result = {}
    for alias, intermediate in aliases.items():
        candidates = bridge.get(_team_key(intermediate), set())
        if len(candidates) == 1:
            result[_team_key(alias)] = _team_key(next(iter(candidates)))
    # Archive canonical names are valid aliases for themselves.
    for column in ("home_team_canonical", "away_team_canonical"):
        for canonical in archive[column].dropna().astype(str).unique():
            result[_team_key(canonical)] = _team_key(canonical)
    return result
