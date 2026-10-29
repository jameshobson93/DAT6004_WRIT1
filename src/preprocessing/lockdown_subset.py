"""
Extract an English-language "lockdown & quarantine" subset from the cleaned
COVID-19 tweets file and export it for social network analysis.

Subset definition
-----------------
- Language: English
- Period:   26 Feb - 24 Mar 2020 (28 days = four 7-day blocks)
- Content:  tweet text or hashtags mention lockdown (lockdown, lock down,
            locked down, #uklockdown ...), shelter in place, curfew, or
            quarantine (quarantine, quarantined, #quarantinelife ...)

Each row is flagged with which terms it matched, so the lockdown-only
tweets can still be analysed on their own.

Outputs (written next to the input file)
----------------------------------------
lockdown_subset_tweets.csv  every matching row, incl. standalone tweets
lockdown_edges.csv          Gephi edge list: Source, Target, Type, Weight ...
lockdown_nodes.csv          Gephi node list: Id, Label, degrees, location ...
"""

import argparse
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# File locations
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "COVID-19_Tweets_clean.csv"
OUTPUT_DIR = INPUT_PATH.parent

# --------------------------------------------------------------------------- #
# Subset settings
# --------------------------------------------------------------------------- #
LANGUAGE = "en"
START_DATE = pd.Timestamp("2020-02-26")
END_DATE = pd.Timestamp("2020-03-24")

TERM_PATTERNS = {
    "mentions_lockdown": r"lock[\s-]?down|locked[\s-]?down|locking[\s-]?down",
    "mentions_shelter_curfew": r"shelter[\s-]?in[\s-]?place|curfew",
    "mentions_quarantine": r"quarantin",
}

# Key events, useful for labelling charts / before-after comparisons
KEY_EVENTS = {
    "2020-03-09": "Italy national lockdown",
    "2020-03-11": "WHO declares pandemic",
    "2020-03-22": "India Janta Curfew",
    "2020-03-23": "UK lockdown announced",
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=True, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df["is_self_edge"] = df["is_self_edge"].map({"True": True, "False": False})
    return df


def build_subset(df: pd.DataFrame) -> pd.DataFrame:
    df = df[
        (df["language"] == LANGUAGE)
        & df["date"].between(START_DATE, END_DATE)
    ].copy()

    searchable = df["tweet"].fillna("").str.lower() + " " + df["hashtags"].fillna("")
    for col, pattern in TERM_PATTERNS.items():
        df[col] = searchable.str.contains(pattern, regex=True)

    df = df[df[list(TERM_PATTERNS)].any(axis=1)].copy()

    # 7-day blocks: week 1 = 26 Feb-3 Mar, 2 = 4-10 Mar, 3 = 11-17 Mar, 4 = 18-24 Mar
    df["week"] = (df["date"] - START_DATE).dt.days // 7 + 1
    df["after_who_declaration"] = df["date"] >= pd.Timestamp("2020-03-11")
    return df.reset_index(drop=True)


def build_edges(sub: pd.DataFrame) -> pd.DataFrame:
    """Aggregate interactions (no self-loops) into a weighted directed edge list."""
    inter = sub[~sub["is_self_edge"]]
    edges = (
        inter.groupby(["author", "recipient"])
        .agg(
            Weight=("tweet", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            first_week=("week", "min"),
            main_relationship=("relationship", lambda s: s.mode().iat[0]),
            lockdown_edge=("mentions_lockdown", "any"),
        )
        .reset_index()
        .rename(columns={"author": "Source", "recipient": "Target"})
    )
    edges.insert(2, "Type", "Directed")
    return edges


def build_nodes(sub: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    ids = pd.Index(pd.unique(pd.concat([sub["author"], sub["recipient"]])), name="Id")
    nodes = pd.DataFrame(index=ids)
    nodes["Label"] = nodes.index

    nodes["rows_authored"] = sub.groupby("author").size()
    nodes["in_degree"] = edges.groupby("Target").size()
    nodes["out_degree"] = edges.groupby("Source").size()
    nodes["weighted_in_degree"] = edges.groupby("Target")["Weight"].sum()
    nodes["weighted_out_degree"] = edges.groupby("Source")["Weight"].sum()
    nodes = nodes.fillna(0)
    count_cols = [c for c in nodes.columns if c != "Label"]
    nodes[count_cols] = nodes[count_cols].astype(int)

    # Activity timing for the account (as author or recipient)
    as_author = sub[["author", "week"]].rename(columns={"author": "Id"})
    as_recip = sub[["recipient", "week"]].rename(columns={"recipient": "Id"})
    weeks = pd.concat([as_author, as_recip]).groupby("Id")["week"]
    nodes["first_week"] = weeks.min()
    nodes["last_week"] = weeks.max()

    # Most common known location (only ~1% of rows have one)
    loc = sub.dropna(subset=["location"]).groupby("author")["location"].agg(lambda s: s.mode().iat[0])
    nodes["location"] = loc
    nodes["isolated"] = (nodes["in_degree"] + nodes["out_degree"]) == 0
    return nodes.reset_index()


def report(sub: pd.DataFrame, edges: pd.DataFrame, nodes: pd.DataFrame) -> None:
    inter = sub[~sub["is_self_edge"]]
    print("=== Lockdown & quarantine subset ===")
    print(f"Rows (incl. standalone tweets): {len(sub):,}")
    print(f"Nodes (accounts):               {len(nodes):,}  "
          f"({(~nodes['isolated']).sum():,} connected by at least one edge)")
    print(f"Interaction edges:              {len(inter):,}  "
          f"({len(edges):,} unique account pairs)")
    print(f"Date range:                     {sub['date'].min():%d %b} - {sub['date'].max():%d %b %Y}")

    print("\nRows matching each term group (rows can match several):")
    for col in TERM_PATTERNS:
        print(f"  {col:<26}{sub[col].sum():>7,}")

    print("\nInteraction edges per week:")
    print(inter.groupby("week").size().rename("edges").to_string())

    print("\nRelationship types:")
    print(inter["relationship"].value_counts().to_string())

    print("\nTop 10 accounts by weighted in-degree:")
    print(nodes.nlargest(10, "weighted_in_degree")[["Id", "weighted_in_degree"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="?", default=INPUT_PATH)
    parser.add_argument("-o", "--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    sub = build_subset(load(args.input))
    edges = build_edges(sub)
    nodes = build_nodes(sub, edges)
    report(sub, edges, nodes)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "lockdown_subset_tweets.csv": sub,
        "lockdown_edges.csv": edges,
        "lockdown_nodes.csv": nodes,
    }
    for name, frame in outputs.items():
        path = args.output_dir / name
        frame.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
