"""
Clean and format the COVID-19 tweets dataset for analysis.

Why the raw file looks messy in Excel
-------------------------------------
1. It is SEMICOLON-delimited, so Excel (expecting commas in UK/US locales)
   dumps every row into column A.
2. It is UTF-8 without a byte-order mark, so Excel garbles emoji and
   non-Latin scripts (Thai, Chinese, Arabic, Korean ...).
3. Tweets contain literal double quotes that are NOT CSV quoting, which
   confuses parsers that assume standard quoting.

What this script does
---------------------
- Reads the file with the correct delimiter, encoding and quoting rules,
  keeping every column as text (so usernames such as "413714" stay text).
- Renames columns to snake_case.
- Tidies tweet text: decodes HTML entities (&amp, &gt, &lt - their trailing
  semicolons were lost in the export), collapses runs of whitespace, strips.
- Converts empty strings to proper missing values.
- Parses dates (M/D/YYYY) into real datetimes.
- Normalises language codes (Twitter's legacy 'in' -> 'id', 'iw' -> 'he';
  'und' (undetermined) -> missing).
- Standardises country names (e.g. "Hellas" -> "Greece").
- Lower-cases hashtags and adds a hashtag count.
- Adds a few handy derived columns (date parts, URL / mention counts,
  text length, self-loop flag, simplified platform).
- Removes exact duplicate rows (optional, on by default).
- Writes a comma-separated UTF-8 CSV with a BOM so Excel opens it cleanly,
  plus a Parquet file if pyarrow is installed (faster and keeps dtypes).

Usage
-----
    python src/preprocessing/clean_covid_tweets.py COVID-19_Tweets.csv
    python src/preprocessing/clean_covid_tweets.py COVID-19_Tweets.csv -o cleaned_tweets.csv --keep-duplicates
"""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# File locations
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "COVID-19_Tweets.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "COVID-19_Tweets_clean.csv"

# --------------------------------------------------------------------------- #
# Lookup tables
# --------------------------------------------------------------------------- #
COLUMN_NAMES = {
    "Author": "author",
    "Recipient": "recipient",
    "Tweet": "tweet",
    "Hashtags": "hashtags",
    "Language": "language",
    "Relationship": "relationship",
    "Location": "location",
    "Date": "date",
    "Source": "source",
}

# Twitter used some pre-ISO-639-1 codes
LANGUAGE_FIXES = {"in": "id", "iw": "he", "und": pd.NA}

# Make country names consistent and recognisable
LOCATION_FIXES = {
    "Hellas": "Greece",
    "People's Republic of China": "China",
    "Republic of Korea": "South Korea",
    "Islamic Republic of Iran": "Iran",
    "Hashemite Kingdom of Jordan": "Jordan",
    "Kingdom of Saudi Arabia": "Saudi Arabia",
    "Republic of the Philippines": "Philippines",
    "The Netherlands": "Netherlands",
    "Republic of Serbia": "Serbia",
    "Republic of Slovenia": "Slovenia",
    "Republic of Mozambique": "Mozambique",
    "Slovak Republic": "Slovakia",
    "Congo Brazzaville": "Republic of the Congo",
    "Democratic Republic of Congo": "Democratic Republic of the Congo",
    "La Réunion": "Réunion",
}

# HTML entities lost their semicolons because ';' was the field delimiter
HTML_ENTITY_RE = re.compile(r"&(amp|gt|lt|quot);?")
HTML_ENTITIES = {"amp": "&", "gt": ">", "lt": "<", "quot": '"'}

URL_RE = r"https?://\S+"
MENTION_RE = r"(?<!\w)@\w+"


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def load_raw(path: Path) -> pd.DataFrame:
    """Read the semicolon-delimited file with every column as text."""
    return pd.read_csv(
        path,
        sep=";",
        quoting=csv.QUOTE_NONE,   # quotes in tweets are literal characters
        dtype=str,                # don't let pandas turn usernames into numbers
        keep_default_na=False,    # treat "" as "" for now; handled below
        encoding="utf-8",
    )


def clean_text(s: pd.Series) -> pd.Series:
    s = s.str.replace(HTML_ENTITY_RE, lambda m: HTML_ENTITIES[m.group(1)], regex=True)
    s = s.str.replace(r"\s+", " ", regex=True)  # export turned newlines into runs of spaces
    return s.str.strip()


def simplify_platform(source: pd.Series) -> pd.Series:
    """Collapse ~1,800 client names into a few broad platforms."""
    s = source.fillna("").str.lower()
    out = pd.Series("Other", index=source.index, dtype="object")
    out[s.str.contains("android")] = "Android"
    out[s.str.contains(r"iphone|ipad|\bios\b|\bmac\b", regex=True)] = "Apple"
    out[s.str.contains(r"web app|web client|tweetdeck", regex=True)] = "Web"
    out[source.isna()] = pd.NA
    return out.astype("category")


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": len(df)}

    df = df.rename(columns=COLUMN_NAMES)

    # Whitespace and empties
    for col in df.columns:
        df[col] = df[col].str.strip()
    df["tweet"] = clean_text(df["tweet"])
    df = df.replace("", pd.NA)

    # Categorical-ish text columns
    df["author"] = df["author"].str.lower()
    df["recipient"] = df["recipient"].str.lower()
    df["hashtags"] = df["hashtags"].str.lower()
    df["language"] = df["language"].str.lower().replace(LANGUAGE_FIXES)
    df["location"] = df["location"].replace(LOCATION_FIXES)

    # Dates
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    report["unparseable_dates"] = int(df["date"].isna().sum())

    # Duplicates (after normalisation so near-identical rows are caught)
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        report["duplicates_removed"] = before - len(df)

    # Derived columns
    df["day_of_week"] = df["date"].dt.day_name()
    df["week_start"] = (df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D"))
    df["hashtag_count"] = df["hashtags"].str.split().str.len().fillna(0).astype("int16")
    df["url_count"] = df["tweet"].str.count(URL_RE).fillna(0).astype("int16")
    df["mention_count"] = df["tweet"].str.count(MENTION_RE).fillna(0).astype("int16")
    df["tweet_length"] = df["tweet"].str.len().fillna(0).astype("int32")
    df["is_self_edge"] = df["author"] == df["recipient"]
    df["platform"] = simplify_platform(df["source"])

    # Memory-friendly dtypes for low-cardinality columns
    for col in ["language", "relationship", "location", "day_of_week"]:
        df[col] = df[col].astype("category")

    column_order = [
        "date", "week_start", "day_of_week",
        "author", "recipient", "relationship", "is_self_edge",
        "tweet", "tweet_length", "hashtags", "hashtag_count",
        "url_count", "mention_count",
        "language", "location", "source", "platform",
    ]
    df = df[column_order].sort_values(["date", "author"], kind="stable").reset_index(drop=True)

    report["rows_out"] = len(df)
    return df, report


def save(df: pd.DataFrame, out_csv: Path) -> list[Path]:
    written = []
    # utf-8-sig adds a BOM so Excel detects UTF-8 (emoji, Thai, Arabic etc.)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    written.append(out_csv)
    try:
        out_parquet = out_csv.with_suffix(".parquet")
        df.to_parquet(out_parquet, index=False)
        written.append(out_parquet)
    except ImportError:
        print("pyarrow not installed - skipping Parquet output (pip install pyarrow)")
    return written


def summarise(df: pd.DataFrame, report: dict) -> None:
    print("\n=== Cleaning report ===")
    for k, v in report.items():
        print(f"{k:>20}: {v:,}")
    print(f"{'date range':>20}: {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
    print(f"{'unique authors':>20}: {df['author'].nunique():,}")
    print(f"{'unique tweets':>20}: {df['tweet'].nunique():,}")
    print("\nMissing values (%):")
    print((df.isna().mean() * 100).round(1)[lambda s: s > 0].to_string())
    print("\nRelationship types:")
    print(df["relationship"].value_counts().to_string())
    print("\nTop languages:")
    print(df["language"].value_counts().head(10).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="?", default=INPUT_PATH,
                        help=f"Path to the raw CSV (default: {INPUT_PATH})")
    parser.add_argument("-o", "--output", type=Path, default=OUTPUT_PATH,
                        help=f"Where to save the cleaned CSV (default: {OUTPUT_PATH})")
    parser.add_argument("--keep-duplicates", action="store_true", help="Don't drop exact duplicate rows")
    args = parser.parse_args()

    raw = load_raw(args.input)
    df, report = clean(raw, drop_duplicates=not args.keep_duplicates)
    summarise(df, report)
    for path in save(df, args.output):
        print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
