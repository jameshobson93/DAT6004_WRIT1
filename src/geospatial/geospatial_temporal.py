#Import the required packages
import datetime
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


# Set file paths and configuration

MAIN_FILE = os.path.join("data", "processed", "COVID-19_Tweets_expanded_policy_filter_tokenised_nodes_fixed.xlsx")
OUTPUT_DIR = "output_task5"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Optional: set paths to your Task 4 RoBERTa output and Task 3 node metrics
# Leave as None to run immediately on the main dataset alone
ROBERTA_FILE = "data/processed/covid19_edges_with_roberta_sentiment.xlsx"          # e.g., "output/roberta_sentiment.xlsx"
ROBERTA_LABEL_COL = "roberta_sentiment"  # Update to match your sentiment column name
NODES_METRICS_FILE = "output/network/node_metrics.csv"    # e.g., "output/node_metrics.csv"

MIN_COUNTRY_N = 10           # Threshold for individual country comparison
PERIOD_ORDER = ["To 29 Feb", "1–10 Mar", "11–17 Mar", "18–24 Mar"]


# Load data and standardise UK date format

ef = pd.read_excel(MAIN_FILE, sheet_name="Expanded_Filter")

def fix_excel_date(val):
    """Repairs Excel UK-locale M/D/YYYY -> D/M/YYYY swap for datetime cells."""
    if pd.isna(val):
        return pd.NaT
    if isinstance(val, (datetime.datetime, pd.Timestamp)):
        return pd.Timestamp(year=val.year, month=val.day, day=val.month)
    return pd.to_datetime(str(val).strip(), format="%m/%d/%Y", errors="coerce")

ef["Clean_Date"] = ef["Date"].apply(fix_excel_date)

def assign_period(d):
    if d <= pd.Timestamp("2020-02-29"):
        return "To 29 Feb"
    elif d <= pd.Timestamp("2020-03-10"):
        return "1–10 Mar"
    elif d <= pd.Timestamp("2020-03-17"):
        return "11–17 Mar"
    else:
        return "18–24 Mar"

ef["Period"] = ef["Clean_Date"].apply(assign_period)

# Optional merge: RoBERTa sentiment (by Source row)
if ROBERTA_FILE:
    rob = (
        pd.read_excel(ROBERTA_FILE)
        if ROBERTA_FILE.endswith(".xlsx")
        else pd.read_csv(ROBERTA_FILE)
    )
    ef = ef.merge(
        rob[["Source row", ROBERTA_LABEL_COL]].drop_duplicates("Source row"),
        on="Source row",
        how="left",
    )

# Optional merge: Task 3 network/community metrics (by Author)
if NODES_METRICS_FILE:
    nodes_m = pd.read_csv(NODES_METRICS_FILE)
    # Assumes node ID column is named 'Node' or 'Author'
    id_col = "Node" if "Node" in nodes_m.columns else "Author"
    ef = ef.merge(nodes_m, left_on="Author", right_on=id_col, how="left")


# Missingness audit and country level summary table

total_rows = len(ef)
loc_df = ef[ef["Location"].notna()].copy()
missing_n = total_rows - len(loc_df)
missing_pct = (missing_n / total_rows) * 100

print(f"Total records: {total_rows:,}")
print(f"Geolocated records: {len(loc_df):,} ({100 - missing_pct:.1f}%)")
print(f"Missing Location: {missing_n:,} ({missing_pct:.1f}%)")
print(f"Unique geolocated authors: {loc_df['Author'].nunique()} across {loc_df['Location'].nunique()} countries\n")

# Group countries below threshold into 'Other'
country_counts = loc_df["Location"].value_counts()
top_countries = country_counts[country_counts >= MIN_COUNTRY_N].index.tolist()
loc_df["Country_Group"] = loc_df["Location"].where(
    loc_df["Location"].isin(top_countries),
    f"Other ({loc_df['Location'].nunique() - len(top_countries)} countries)",
)

# Build Country Summary Table (all 15 countries)
summary_rows = []
for country, grp in loc_df.groupby("Location"):
    row = {
        "Country": country,
        "Tweets": len(grp),
        "Unique_Authors": grp["Author"].nunique(),
        "Top_Policy_Category": grp["Policy categories"].mode().iloc[0],
        "Top_Relationship": grp["Relationship"].mode().iloc[0],
    }
    if ROBERTA_FILE and ROBERTA_LABEL_COL in grp.columns:
        sent_dist = grp[ROBERTA_LABEL_COL].value_counts(normalize=True) * 100
        row["RoBERTa_Neg_%"] = round(sent_dist.get("Negative", 0.0), 1)
        row["RoBERTa_Neu_%"] = round(sent_dist.get("Neutral", 0.0), 1)
        row["RoBERTa_Pos_%"] = round(sent_dist.get("Positive", 0.0), 1)
    if NODES_METRICS_FILE and "in_degree" in grp.columns:
        row["Mean_In_Degree"] = round(grp["in_degree"].mean(), 2)
    summary_rows.append(row)

country_summary = (
    pd.DataFrame(summary_rows)
    .sort_values("Tweets", ascending=False)
    .reset_index(drop=True)
)
country_summary.to_csv(os.path.join(OUTPUT_DIR, "task5_country_summary.csv"), index=False)
print(country_summary.to_string(index=False))

#
# FIGURE 1: COUNTRY x PERIOD HEATMAP (SEABORN)

other_label = f"Other ({loc_df['Location'].nunique() - len(top_countries)} countries)"
row_order = top_countries + [other_label]

ct = (
    pd.crosstab(loc_df["Country_Group"], loc_df["Period"])
    .reindex(index=row_order, columns=PERIOD_ORDER, fill_value=0)
)
ct.to_csv(os.path.join(OUTPUT_DIR, "task5_country_period_counts.csv"))

plt.figure(figsize=(8.5, 4.5))
sns.heatmap(
    ct,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    linewidths=0.6,
    cbar_kws={"label": "Geolocated Tweet / Mention Records"},
)
plt.title(
    "Geolocated Policy Discussion by Country and Period (n = 188; 98.3% Missing Location)",
    fontsize=11,
    pad=12,
)
plt.xlabel("Time Period (WHO Pandemic Declaration: 11 Mar 2020)")
plt.ylabel("Country (Threshold: n ≥ 10)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task5_country_period_heatmap.png"), dpi=300)
plt.close()


# FIGURE 2: COUNTRY-LEVEL CHOROPLETH MAP (PLOTLY)

# Standardise country names for Plotly's built-in country-name matching
plotly_name_map = {
    "Republic of the Philippines": "Philippines",
    "The Netherlands": "Netherlands",
}
map_df = country_summary.copy()
map_df["Plotly_Country"] = map_df["Country"].replace(plotly_name_map)

fig = px.choropleth(
    map_df,
    locations="Plotly_Country",
    locationmode="country names",
    color="Tweets",
    hover_name="Country",
    hover_data=["Tweets", "Unique_Authors", "Top_Policy_Category"],
    color_continuous_scale="Blues",
    title=(
        "Country-Level Distribution of Geolocated COVID-19 Policy Tweets<br>"
        "<sup>Country-level aggregation only (n = 188 records across 15 countries; "
        "98.3% of dataset lacks location data)</sup>"
    ),
)
fig.update_geos(showframe=False, showcoastlines=True, projection_type="natural earth")
fig.update_layout(margin={"r": 10, "t": 60, "l": 10, "b": 10})
fig.write_html(os.path.join(OUTPUT_DIR, "task5_choropleth_map.html"))
print(f"\nSaved outputs to '{OUTPUT_DIR}/'")