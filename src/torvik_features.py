"""Conservative, auditable integration of date-stamped Bart Torvik ratings."""
import re
import unicodedata
import pandas as pd


def _team_key(value):
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]", "", text)


def merge_torvik_features(ratings, torvik, blend=0.25):
    """Blend Torvik adjusted efficiencies/tempo into ESPN-derived ratings.

    Only unambiguous normalized exact team-name matches are accepted. No fuzzy
    matching is used. A downstream prediction uses the Torvik blend only when
    both teams have a matched Torvik row.
    """
    if ratings is None or ratings.empty or torvik is None or torvik.empty:
        return ratings.copy() if ratings is not None else pd.DataFrame()
    if not 0.0 <= float(blend) <= 1.0:
        raise ValueError("Torvik blend must be between 0 and 1.")
    required = {"team", "torvik_adj_o", "torvik_adj_d"}
    if not required.issubset(torvik.columns):
        raise ValueError("Torvik features require team, torvik_adj_o, and torvik_adj_d.")
    base = ratings.copy()
    external = torvik.copy()
    base["_team_key"] = base.team.map(_team_key)
    external["_team_key"] = external.team.map(_team_key)
    external = external.dropna(subset=["torvik_adj_o", "torvik_adj_d"])
    # Reject ambiguous keys on either side rather than silently joining the wrong school.
    base_counts = base._team_key.value_counts()
    ext_counts = external._team_key.value_counts()
    ambiguous_base_keys = set(base_counts[base_counts > 1].index)
    external = external[
        external._team_key.map(ext_counts).eq(1)
        & ~external._team_key.isin(ambiguous_base_keys)
    ]
    columns = ["_team_key", "torvik_adj_o", "torvik_adj_d"]
    if "torvik_tempo" in external:
        columns.append("torvik_tempo")
    if "torvik_snapshot_date" in external:
        columns.append("torvik_snapshot_date")
    external = external[columns]
    merged = base.merge(external, on="_team_key", how="left", validate="many_to_one")
    merged["torvik_matched"] = merged.torvik_adj_o.notna() & merged.torvik_adj_d.notna()
    merged["torvik_blend_weight"] = float(blend)
    merged["off_adj_model"] = merged.off_adj
    merged["def_adj_model"] = merged.def_adj
    merged["pace_model"] = merged.pace
    matched = merged.torvik_matched
    merged.loc[matched, "off_adj_model"] = (
        (1.0 - blend) * merged.loc[matched, "off_adj"] +
        blend * merged.loc[matched, "torvik_adj_o"]
    )
    merged.loc[matched, "def_adj_model"] = (
        (1.0 - blend) * merged.loc[matched, "def_adj"] +
        blend * merged.loc[matched, "torvik_adj_d"]
    )
    if "torvik_tempo" in merged:
        tempo_matched = matched & merged.torvik_tempo.notna()
        merged.loc[tempo_matched, "pace_model"] = (
            (1.0 - blend) * merged.loc[tempo_matched, "pace"] +
            blend * merged.loc[tempo_matched, "torvik_tempo"]
        )
    return merged.drop(columns=["_team_key"])
