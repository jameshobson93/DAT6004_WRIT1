"""
COVID-19 tweet network analysis

Analyses a user-to-user tweet network supplied as two Excel files:

  covid19_edges.xlsx  columns: Edge ID, Source row, Source node, Target node,
                      Relationship, Date, Policy categories, Matched keywords
  covid19_nodes.xlsx  columns: Node, Outgoing/Incoming/Total edge records

Steps
  1. Load the data and repair Excel's UK-locale day/month date swap
  2. Build a weighted, directed user-to-user graph (standalone tweets excluded)
  3. Structural overview: components, reciprocity, degree inequality,
     assortativity, clustering and k-cores
  4. Centrality: in-degree, PageRank, betweenness; hub and component profiles
  5. Louvain communities in the giant component, and the brokers between them
  6. Topics over time, topic-level network profiles, giant-component growth
  7. Data-collection check on Retweet vs MentionsInRetweet edges
  8. Figures: network structure and topic trends
  9. Optional CSV export of node metrics and date-corrected edges

Usage
  python src/network/covid19_network_analysis.py [--export] [--seed 42]

Requirements: pandas, openpyxl, numpy, networkx (>= 2.8), matplotlib

Note: Louvain community detection and spring layouts are stochastic. Results
are fixed by the seeds used here, but exact community counts can differ
slightly across networkx versions.
"""

import argparse
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)

AMPLIFICATION = ["Retweet", "MentionsInRetweet"]
DIALOGUE = ["Mentions", "Replies to"]

# Analysis periods. 11 March 2020 is the WHO pandemic declaration.
PERIODS = [
    ("To 29 Feb", pd.Timestamp.min),
    ("1–10 Mar", pd.Timestamp("2020-03-01")),
    ("11–17 Mar", pd.Timestamp("2020-03-11")),
    ("18–24 Mar", pd.Timestamp("2020-03-18")),
]
PERIOD_ORDER = [name for name, _ in PERIODS]

PALETTE = ["#d1495b", "#2e86ab", "#edae49", "#66a182", "#8d6a9f",
           "#e07a5f", "#3d5a80", "#00798c", "#c9a227", "#9c6644"]
TOPIC_COLOURS = {
    "Lockdown / movement": "#d1495b",
    "Quarantine / isolation": "#2e86ab",
    "Preparedness / emergency": "#edae49",
    "Testing / tracing / transmission": "#66a182",
    "Distancing / gatherings": "#8d6a9f",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def gini(values):
    """Gini coefficient of a non-negative array (0 = equal, 1 = concentrated)."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float("nan")
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def short_id(node):
    return str(node).replace("USER_", "")


def ordered_subgraph(U, nodes):
    """Induced undirected subgraph with nodes and edges in sorted order.

    networkx iterates small subgraph views in Python set order, which varies
    between runs (string hash randomisation). Louvain and spring layouts depend
    on node order, so building the subgraph in sorted order makes them
    reproducible.
    """
    nodes = sorted(nodes)
    H = nx.Graph()
    H.add_nodes_from(nodes)
    edges = sorted((min(u, v), max(u, v), w)
                   for u, v, w in U.subgraph(nodes).edges(data="weight", default=1))
    H.add_weighted_edges_from(edges)
    return H


def assign_period(date):
    label = PERIODS[0][0]
    for name, start in PERIODS:
        if date >= start:
            label = name
    return label


# ---------------------------------------------------------------------------
# 1. Load and clean
# ---------------------------------------------------------------------------

def fix_date(value):
    """Undo Excel's UK-locale day/month swap.

    The source dates were US-style M/D/YYYY text. UK Excel converted every
    value that could also be read as D/M/YYYY (e.g. '3/6/2020', 6 March,
    became 3 June) and left the rest (e.g. '3/22/2020') as text. Converted
    values are swapped back; text values are parsed as M/D/YYYY.
    """
    if isinstance(value, dt.datetime):  # also covers pd.Timestamp
        if value.day > 12:  # cannot have been swapped; keep as-is
            return pd.Timestamp(value)
        return pd.Timestamp(year=value.year, month=value.day, day=value.month)
    return pd.to_datetime(str(value).strip(), format="%m/%d/%Y")


def load_data(edges_path, nodes_path):
    section("DATA LOADING AND CLEANING")
    edges = pd.read_excel(edges_path)
    nodes = pd.read_excel(nodes_path)

    is_converted = edges["Date"].map(lambda v: isinstance(v, dt.datetime))
    converted_days = edges.loc[is_converted, "Date"].map(lambda v: v.day)
    print(f"Edges: {len(edges):,}   Nodes: {len(nodes):,}")
    print(f"Dates stored as Excel dates (swapped back): {is_converted.sum():,}; "
          f"day-of-month values seen: {sorted(int(d) for d in converted_days.unique())}")
    print(f"Dates stored as text (parsed as M/D/YYYY): {(~is_converted).sum():,}")

    edges["date"] = edges["Date"].map(fix_date)
    edges["self_loop"] = edges["Source node"] == edges["Target node"]
    edges["categories"] = edges["Policy categories"].str.split("; ")
    edges["period"] = edges["date"].map(assign_period)

    print(f"Corrected date range: {edges['date'].min():%d %b %Y} to "
          f"{edges['date'].max():%d %b %Y}")
    print("\nRelationship counts:")
    print(edges["Relationship"].value_counts().to_string())
    print("\nSelf-loops by relationship (standalone tweets / self-retweets):")
    print(edges[edges["self_loop"]]["Relationship"].value_counts().to_string())
    return edges, nodes


# ---------------------------------------------------------------------------
# 2. Graph construction
# ---------------------------------------------------------------------------

def build_graph(edges, nodes):
    """Weighted DiGraph of user -> user interactions (self-loops excluded)."""
    interactions = edges[~edges["self_loop"]].copy()
    G = nx.DiGraph()
    G.add_nodes_from(nodes["Node"])
    G.add_nodes_from(edges["Source node"])
    G.add_nodes_from(edges["Target node"])
    pair_counts = interactions.groupby(["Source node", "Target node"]).size()
    for (source, target), weight in pair_counts.items():
        G.add_edge(source, target, weight=int(weight))
    return G, interactions


# ---------------------------------------------------------------------------
# 3. Structural overview
# ---------------------------------------------------------------------------

def structural_overview(G, interactions):
    section("1. STRUCTURAL OVERVIEW")
    active = [v for v in G if G.degree(v) > 0]
    indeg = np.array([G.in_degree(v) for v in active])
    outdeg = np.array([G.out_degree(v) for v in active])

    print(f"Total users: {G.number_of_nodes():,}")
    print(f"Users with at least one tie: {len(active):,}")
    print(f"Users with only standalone tweets (isolates): "
          f"{G.number_of_nodes() - len(active):,}")
    print(f"Interaction edges: {len(interactions):,} -> "
          f"unique directed ties: {G.number_of_edges():,}")
    print(f"Density: {nx.density(G):.2e}")
    print(f"Reciprocity: {nx.reciprocity(G):.4f}")

    print("\nRoles among active users:")
    print(f"  Only send (out>0, in=0):   {((outdeg > 0) & (indeg == 0)).sum():,}")
    print(f"  Only receive (in>0, out=0): {((indeg > 0) & (outdeg == 0)).sum():,}")
    print(f"  Both:                       {((indeg > 0) & (outdeg > 0)).sum():,}")

    print(f"\nGini of in-degree:  {gini(indeg):.3f}")
    print(f"Gini of out-degree: {gini(outdeg):.3f}")
    ranked = np.sort(indeg)[::-1]
    for k in [1, 10, 20, 50, 100]:
        print(f"  Top {k:>3} accounts' share of incoming ties: "
              f"{ranked[:k].sum() / ranked.sum():.1%}")
    print("In-degree distribution (first 15 values):",
          pd.Series(indeg).value_counts().sort_index().head(15).to_dict())
    print("Out-degree distribution (first 15 values):",
          pd.Series(outdeg).value_counts().sort_index().head(15).to_dict())

    # Components as sorted lists (largest first) so downstream order is reproducible
    wcc = [sorted(c) for c in sorted(
        (c for c in nx.weakly_connected_components(G) if len(c) > 1),
        key=len, reverse=True)]
    sizes = [len(c) for c in wcc]
    print(f"\nWeakly connected components (excluding isolates): {len(wcc):,}")
    print(f"  Components that are just a pair: {sizes.count(2):,}")
    print(f"  Ten largest: {sizes[:10]}")
    print(f"  Giant component: {sizes[0]:,} users = "
          f"{sizes[0] / len(active):.1%} of active users")
    largest_scc = max(len(c) for c in nx.strongly_connected_components(G))
    print(f"Largest strongly connected component: {largest_scc}")

    U = G.to_undirected()
    giant = ordered_subgraph(U, wcc[0])
    print(f"\nDegree assortativity (undirected): "
          f"{nx.degree_assortativity_coefficient(U):.3f}")
    print(f"Out->in assortativity (directed):  "
          f"{nx.degree_assortativity_coefficient(G, x='out', y='in'):.3f}")
    print(f"Giant component: {giant.number_of_nodes():,} nodes, "
          f"{giant.number_of_edges():,} edges")
    print(f"  Average clustering: {nx.average_clustering(giant):.4f}")
    print(f"  Transitivity:       {nx.transitivity(giant):.4f}")

    core = pd.Series(nx.core_number(ordered_subgraph(U, active)))
    print(f"Max k-core: {core.max()}; users per core level: "
          f"{core.value_counts().sort_index().to_dict()}")
    return active, wcc, U


# ---------------------------------------------------------------------------
# 4. Centrality, hub and component profiles
# ---------------------------------------------------------------------------

def compute_metrics(G, U, active, wcc):
    GA = G.subgraph(active)
    giant = ordered_subgraph(U, wcc[0])
    metrics = pd.DataFrame({
        "in_degree": dict(GA.in_degree()),
        "in_weight": dict(GA.in_degree(weight="weight")),
        "out_degree": dict(GA.out_degree()),
        "pagerank": nx.pagerank(GA, weight="weight"),
    })
    metrics["betweenness_giant"] = pd.Series(nx.betweenness_centrality(giant))
    metrics["component"] = pd.Series({v: i for i, c in enumerate(wcc) for v in c})
    return metrics


def incoming_profile(interactions, node):
    """How, when and on what topic a node was referenced by others."""
    sub = interactions[interactions["Target node"] == node]
    rel = sub["Relationship"].value_counts(normalize=True)
    cats = sub.explode("categories")["categories"].value_counts(normalize=True)
    days = sub["date"].value_counts(normalize=True)
    return pd.Series({
        "top_relationship": rel.index[0],
        "rel_share": round(rel.iloc[0], 2),
        "top_category": cats.index[0],
        "cat_share": round(cats.iloc[0], 2),
        "top_keyword": sub["Matched keywords"].value_counts().index[0],
        "days_active": sub["date"].nunique(),
        "peak_day": days.index[0].strftime("%d %b"),
        "peak_share": round(days.iloc[0], 2),
    })


def outgoing_profile(interactions, node):
    sub = interactions[interactions["Source node"] == node]
    return pd.Series({
        "relationships": sub["Relationship"].value_counts().to_dict(),
        "categories": sub.explode("categories")["categories"]
                         .value_counts().head(2).to_dict(),
        "days": sub["date"].nunique(),
    })


def component_summaries(interactions, wcc, metrics, top=20):
    rows = []
    for i, comp in enumerate(wcc[:top]):
        sub = interactions[interactions["Source node"].isin(comp)]
        ranked = metrics.loc[comp].sort_values("in_degree", ascending=False, kind="stable")
        cats = sub.explode("categories")["categories"].value_counts(normalize=True)
        days = sub["date"].value_counts(normalize=True)
        hub_in = int(ranked["in_degree"].iloc[0])
        rows.append({
            "component": i,
            "size": len(comp),
            "edges": len(sub),
            "hub": ranked.index[0],
            "hub_in": hub_in,
            "hub_reach": round(hub_in / (len(comp) - 1), 2),
            "top_category": cats.index[0],
            "cat_share": round(cats.iloc[0], 2),
            "top_keyword": sub["Matched keywords"].value_counts().index[0],
            "days": sub["date"].nunique(),
            "peak_day": days.index[0].strftime("%d %b"),
            "peak_share": round(days.iloc[0], 2),
        })
    return pd.DataFrame(rows)


def centrality_report(metrics, interactions, wcc):
    section("2. CENTRALITY AND HUBS")
    top_in = metrics.sort_values("in_degree", ascending=False).head(15)
    top_in = top_in.join(top_in.index.to_series().apply(
        lambda v: incoming_profile(interactions, v)))
    print("Top 15 accounts by in-degree (times retweeted/mentioned/replied to):")
    print(top_in.round(4).to_string())

    print("\nTop 10 by PageRank:")
    print(metrics.sort_values("pagerank", ascending=False).head(10)
          [["in_degree", "pagerank", "component"]].round(4).to_string())

    print("\nTop 10 by betweenness (giant component):")
    print(metrics.sort_values("betweenness_giant", ascending=False).head(10)
          [["in_degree", "out_degree", "betweenness_giant", "pagerank"]]
          .round(4).to_string())

    top_out = metrics.sort_values("out_degree", ascending=False).head(10)
    print("\nTop 10 by out-degree (most active engagers):")
    print(top_out[["out_degree", "in_degree"]].join(
        top_out.index.to_series().apply(
            lambda v: outgoing_profile(interactions, v))).to_string())

    top20 = metrics.sort_values("in_degree", ascending=False).head(20)
    print(f"\nTop-20 hubs inside the giant component: "
          f"{(top20['component'] == 0).sum()}")

    comps = component_summaries(interactions, wcc, metrics)
    print("\nLargest components (hub_reach = share of members the hub reaches):")
    print(comps.head(10).to_string(index=False))
    return comps


# ---------------------------------------------------------------------------
# 5. Communities and brokers
# ---------------------------------------------------------------------------

def community_report(U, wcc, metrics, interactions, seed):
    section("3. COMMUNITIES (LOUVAIN, GIANT COMPONENT) AND BROKERS")
    giant = ordered_subgraph(U, wcc[0])
    comms = sorted(nx.community.louvain_communities(giant, weight="weight", seed=seed),
                   key=len, reverse=True)
    modularity = nx.community.modularity(giant, comms, weight="weight")
    membership = {v: i for i, c in enumerate(comms) for v in c}
    print(f"Communities: {len(comms)}   Modularity: {modularity:.3f}")

    giant_edges = interactions[interactions["Source node"].isin(wcc[0])]
    rows = []
    for i, comm in enumerate(comms[:12]):
        sub = giant_edges[giant_edges["Source node"].isin(comm)
                          & giant_edges["Target node"].isin(comm)]
        ranked = metrics.loc[sorted(comm)].sort_values("in_degree", ascending=False,
                                                        kind="stable")
        cats = sub.explode("categories")["categories"].value_counts(normalize=True)
        rows.append({
            "community": i,
            "size": len(comm),
            "hub": ranked.index[0],
            "hub_in": int(ranked["in_degree"].iloc[0]),
            "top_category": cats.index[0],
            "cat_share": round(cats.iloc[0], 2),
            "second_category": cats.index[1] if len(cats) > 1 else "",
            "top_keyword": sub["Matched keywords"].value_counts().index[0],
            "days": sub["date"].nunique(),
            "peak_day": sub["date"].value_counts().index[0].strftime("%d %b"),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    cross = sum(1 for u, v in giant.edges() if membership[u] != membership[v])
    print(f"\nTies crossing community lines: {cross} of {giant.number_of_edges():,} "
          f"({cross / giant.number_of_edges():.1%})")

    print("\nTop brokers (highest betweenness) and communities they touch:")
    for node in metrics.sort_values("betweenness_giant", ascending=False).head(6).index:
        touched = {membership[n] for n in giant.neighbors(node)} | {membership[node]}
        print(f"  {node}: degree {giant.degree(node)}, betweenness "
              f"{metrics.loc[node, 'betweenness_giant']:.3f}, "
              f"in {metrics.loc[node, 'in_degree']}, out {metrics.loc[node, 'out_degree']}, "
              f"communities touched {len(touched)}")

    active_u = ordered_subgraph(U, [v for v in U if U.degree(v) > 0])
    whole = nx.community.louvain_communities(active_u, weight="weight", seed=seed)
    print(f"\nWhole network (all components): {len(whole):,} communities, "
          f"modularity {nx.community.modularity(active_u, whole, weight='weight'):.3f}")
    return comms, membership, modularity


# ---------------------------------------------------------------------------
# 6. Topics and time
# ---------------------------------------------------------------------------

def topic_and_time_report(edges, interactions):
    section("4. TOPICS AND TIME")
    exploded = edges.explode("categories").reset_index(drop=True)

    topic_share = (pd.crosstab(exploded["period"], exploded["categories"],
                               normalize="index")
                   .reindex(PERIOD_ORDER) * 100)
    print("Topic share of topic-labelled edges by period (%):")
    print(topic_share.T.round(1).to_string())
    print("\nEdges per period:",
          edges["period"].value_counts().reindex(PERIOD_ORDER).to_dict())

    rel_mix = pd.crosstab(edges["period"], edges["Relationship"],
                          normalize="index").reindex(PERIOD_ORDER)
    rel_mix["AMPLIFICATION (RT + MIR)"] = rel_mix[AMPLIFICATION].sum(axis=1)
    rel_mix["DIALOGUE (mentions + replies)"] = rel_mix[DIALOGUE].sum(axis=1)
    print("\nRelationship mix by period (share of edges):")
    print(rel_mix.round(3).to_string())

    rows = []
    for cat, sub in exploded.groupby("categories"):
        linked = sub[~sub["self_loop"]]
        targets = linked.groupby("Target node").size().sort_values(ascending=False)
        rows.append({
            "category": cat,
            "edges": len(sub),
            "standalone": round(sub["self_loop"].mean(), 2),
            "amplification": round(linked["Relationship"].isin(AMPLIFICATION).sum() / len(sub), 2),
            "dialogue": round(linked["Relationship"].isin(DIALOGUE).sum() / len(sub), 2),
            "targets": len(targets),
            "top1_share": round(targets.iloc[0] / targets.sum(), 2),
            "top5_share": round(targets.head(5).sum() / targets.sum(), 2),
            "median_date": sub["date"].median().strftime("%d %b"),
        })
    print("\nTopic-level network profiles (top-k share = concentration of attention):")
    print(pd.DataFrame(rows).sort_values("edges", ascending=False)
          .to_string(index=False))

    per_user = exploded.groupby("Source node")["categories"].nunique()
    counts = per_user.value_counts().sort_index()
    print(f"\nPosters by number of topics engaged: {counts.to_dict()} "
          f"({counts.get(1, 0) / counts.sum():.1%} engage with one topic only)")

    print("\nCumulative growth of the giant component:")
    print(f"  {'Date':<8}{'Active users':>14}{'Giant':>8}{'Share':>8}")
    for day in sorted(interactions["date"].unique()):
        sub = interactions[interactions["date"] <= day]
        H = nx.Graph()
        H.add_edges_from(zip(sub["Source node"], sub["Target node"]))
        giant_size = len(max(nx.connected_components(H), key=len))
        print(f"  {pd.Timestamp(day):%d %b}{H.number_of_nodes():>14,}"
              f"{giant_size:>8,}{giant_size / H.number_of_nodes():>8.1%}")
    return topic_share


# ---------------------------------------------------------------------------
# 7. Data-collection check
# ---------------------------------------------------------------------------

def collection_check(edges):
    section("5. DATA-COLLECTION CHECK: RETWEET vs MENTIONSINRETWEET")
    daily = (edges[edges["date"] >= "2020-02-27"]
             .groupby(["date", "Relationship"]).size().unstack(fill_value=0))
    daily.index = daily.index.strftime("%d %b")
    print("Daily edges by relationship:")
    print(daily.to_string())

    mir = edges[edges["Relationship"] == "MentionsInRetweet"]
    rt = edges[edges["Relationship"] == "Retweet"]
    print("\nMentionsInRetweet sources that also have a Retweet edge the same day:")
    for day, sub in mir.groupby("date"):
        if len(sub) < 50:
            continue
        mir_sources = set(sub["Source node"])
        rt_sources = set(rt.loc[rt["date"] == day, "Source node"])
        print(f"  {day:%d %b}: {len(mir_sources & rt_sources)} of {len(mir_sources)}")
    print(f"\nEdges per source row: {edges.groupby('Source row').size().max()} "
          f"(1 means each tweet row yields exactly one edge)")
    print("If retweets were captured consistently, most retweeters with mentions "
          "would also carry a Retweet edge.\nTreat Retweet + MentionsInRetweet "
          "together as 'amplification' when comparing periods.")


# ---------------------------------------------------------------------------
# 8. Figures
# ---------------------------------------------------------------------------

def plot_network(U, wcc, comms, membership, modularity, metrics, comps, outpath,
                 n_labels=5):
    giant = ordered_subgraph(U, wcc[0])
    fig = plt.figure(figsize=(18, 10), dpi=150)

    # Left: giant component coloured by community
    ax = fig.add_axes([0.0, 0.02, 0.58, 0.9])
    pos = nx.spring_layout(giant, k=0.035, iterations=300, seed=7, weight=None)
    colours = [PALETTE[membership[v]] if membership[v] < len(PALETTE) else "#c8c8c8"
               for v in giant]
    sizes = [4 + 1.6 * metrics.loc[v, "in_degree"] for v in giant]
    nx.draw_networkx_edges(giant, pos, ax=ax, edge_color="#9a9a9a", width=0.35, alpha=0.5)
    nx.draw_networkx_nodes(giant, pos, ax=ax, node_size=sizes, node_color=colours,
                           linewidths=0.2, edgecolors="white")

    # Label top hubs; hubs drawn on top of each other share one label
    coords = np.array(list(pos.values()))
    threshold = 0.03 * (coords.max(axis=0) - coords.min(axis=0)).max()
    labels = []  # [anchor_node, [node ids]]
    candidates = (metrics.loc[wcc[0]]
                  .sort_values("in_degree", ascending=False).index[:10])
    for node in candidates:
        near = next((lab for lab in labels
                     if np.linalg.norm(pos[node] - pos[lab[0]]) < threshold), None)
        if near:
            near[1].append(node)
        elif len(labels) < n_labels:
            labels.append([node, [node]])
    broker = (metrics.loc[wcc[0]]
              .sort_values("betweenness_giant", ascending=False).index[0])
    if all(broker not in ids for _, ids in labels):
        labels.append([broker, [broker]])
    for anchor, ids in labels:
        text = " + ".join(short_id(v) for v in ids)
        if anchor == broker:
            text += " (broker)"
        ax.annotate(text, pos[anchor], xytext=(6, 6), textcoords="offset points",
                    fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.set_title(f"Giant component: {giant.number_of_nodes():,} users, "
                 f"{len(comms)} communities (modularity {modularity:.2f})\n"
                 f"Colour = Louvain community (top {len(PALETTE)}), "
                 f"size = times retweeted/mentioned", fontsize=12, loc="left")
    ax.axis("off")

    # Right: next-largest single-hub cascades, one per (topic, day)
    stars, seen = [], set()
    for _, row in comps.iloc[1:].iterrows():
        key = (row["top_category"], row["peak_day"])
        if row["hub_reach"] >= 0.9 and key not in seen:
            seen.add(key)
            stars.append(row)
        if len(stars) == 4:
            break
    grid = [(0.60, 0.50), (0.80, 0.50), (0.60, 0.10), (0.80, 0.10)]
    for (gx, gy), row in zip(grid, stars):
        H = ordered_subgraph(U, wcc[int(row["component"])])
        p = nx.spring_layout(H, seed=3, iterations=100)
        a = fig.add_axes([gx, gy, 0.18, 0.36])
        nx.draw_networkx_edges(H, p, ax=a, edge_color="#9a9a9a", width=0.4, alpha=0.6)
        nx.draw_networkx_nodes(H, p, ax=a,
                               node_size=[6 + 1.2 * metrics.loc[v, "in_degree"] for v in H],
                               node_color=TOPIC_COLOURS.get(row["top_category"], "#888888"),
                               linewidths=0.2, edgecolors="white")
        a.set_title(f"{row['size']} users · {row['top_category']}\n"
                    f"{row['peak_day']} · hub reaches {row['hub_in']} users", fontsize=9.5)
        a.axis("off")
    if stars:
        lo, hi = min(r["size"] for r in stars), max(r["size"] for r in stars)
        fig.text(0.60, 0.93, "Next-largest components: single-hub cascades", fontsize=12)
        fig.text(0.60, 0.905, f"One account amplified by {lo}–{hi} users, "
                 f"a single topic, in a short burst", fontsize=10, color="#555555")

    fig.savefig(outpath, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {outpath}")


def plot_topic_trends(topic_share, outpath, min_share=10):
    """Line chart of topics that reach at least `min_share`% in any period."""
    shown = [c for c in topic_share.columns if topic_share[c].max() >= min_share]
    shown = sorted(shown, key=lambda c: -topic_share[c].iloc[-1])
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    for i, cat in enumerate(shown):
        ax.plot(topic_share.index, topic_share[cat], marker="o", linewidth=2.2,
                color=TOPIC_COLOURS.get(cat, PALETTE[i % len(PALETTE)]), label=cat)
    ax.set_ylabel("% of topic-labelled edges")
    ax.set_ylim(bottom=0)
    ax.set_title("Share of network activity by policy topic", loc="left", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.savefig(outpath, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {outpath}")


# ---------------------------------------------------------------------------
# 9. Export
# ---------------------------------------------------------------------------

def export_tables(metrics, membership, edges, outdir):
    nodes_out = metrics.copy()
    nodes_out["community_giant"] = pd.Series(membership).astype("Int64")
    nodes_out.index.name = "Node"
    nodes_out.sort_values("in_degree", ascending=False).to_csv(outdir / "node_metrics.csv")

    edges_out = edges.drop(columns=["categories", "self_loop"]).copy()
    edges_out["Date"] = edges_out.pop("date").dt.strftime("%Y-%m-%d")
    edges_out.to_csv(outdir / "edges_dates_fixed.csv", index=False)
    print(f"Saved {outdir / 'node_metrics.csv'} and {outdir / 'edges_dates_fixed.csv'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="COVID-19 tweet network analysis")
    parser.add_argument(
        "--edges",
        default=str(PROJECT_ROOT / "data" / "processed" / "covid19_edges.xlsx"),
    )
    parser.add_argument(
        "--nodes",
        default=str(PROJECT_ROOT / "data" / "processed" / "covid19_nodes.xlsx"),
    )
    parser.add_argument("--outdir", default=str(PROJECT_ROOT / "output"))
    parser.add_argument("--seed", type=int, default=42, help="Louvain seed")
    parser.add_argument("--export", action="store_true",
                        help="Write node_metrics.csv and edges_dates_fixed.csv")
    args = parser.parse_args()
    output_root = Path(args.outdir)
    network_dir = output_root / "network"
    temporal_dir = output_root / "temporal"
    network_dir.mkdir(parents=True, exist_ok=True)
    temporal_dir.mkdir(parents=True, exist_ok=True)

    edges, nodes = load_data(args.edges, args.nodes)
    G, interactions = build_graph(edges, nodes)
    active, wcc, U = structural_overview(G, interactions)
    metrics = compute_metrics(G, U, active, wcc)
    comps = centrality_report(metrics, interactions, wcc)
    comms, membership, modularity = community_report(U, wcc, metrics, interactions, args.seed)
    topic_share = topic_and_time_report(edges, interactions)
    collection_check(edges)

    section("6. FIGURES AND EXPORTS")
    plot_network(U, wcc, comms, membership, modularity, metrics, comps,
                 network_dir / "covid19_network_structure.png")
    plot_topic_trends(topic_share, temporal_dir / "covid19_topic_trends.png")
    if args.export:
        export_tables(metrics, membership, edges, network_dir)


if __name__ == "__main__":
    main()
