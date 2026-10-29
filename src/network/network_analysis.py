from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from networkx.algorithms import community


SOURCE_COLUMN = "Source node"
TARGET_COLUMN = "Target node"
SENTIMENT_COLUMN = "sentiment_compound"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _unique_values(values):
    return " | ".join(sorted(set(values.dropna().astype(str))))


def _load_edges():
    processed_dir = PROJECT_ROOT / "data" / "processed"
    sentiment_file = processed_dir / "covid19_edges_with_sentiment.xlsx"
    original_file = processed_dir / "covid19_edges.xlsx"

    input_file = sentiment_file if sentiment_file.exists() else original_file
    if not input_file.exists():
        raise FileNotFoundError(
            "Could not find covid19_edges_with_sentiment.xlsx or covid19_edges.xlsx."
        )

    edges_df = pd.read_excel(input_file)
    required_columns = {SOURCE_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns.difference(edges_df.columns)
    if missing_columns:
        raise ValueError(
            f"{input_file} is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    invalid_rows = edges_df[[SOURCE_COLUMN, TARGET_COLUMN]].isna().any(axis=1)
    dropped_rows = int(invalid_rows.sum())
    edges_df = edges_df.loc[~invalid_rows].copy()
    if edges_df.empty:
        raise ValueError(f"{input_file} contains no usable source-target edges.")

    return input_file, edges_df, dropped_rows


def _build_graph(edges_df):
    aggregations = {"weight": (SOURCE_COLUMN, "size")}
    if "Relationship" in edges_df.columns:
        aggregations["Relationships"] = ("Relationship", _unique_values)
    if "Policy categories" in edges_df.columns:
        aggregations["Policy categories"] = ("Policy categories", _unique_values)
    if SENTIMENT_COLUMN in edges_df.columns:
        aggregations[SENTIMENT_COLUMN] = (SENTIMENT_COLUMN, "mean")

    aggregated_edges = (
        edges_df.groupby([SOURCE_COLUMN, TARGET_COLUMN], as_index=False)
        .agg(**aggregations)
    )
    graph = nx.from_pandas_edgelist(
        aggregated_edges,
        source=SOURCE_COLUMN,
        target=TARGET_COLUMN,
        edge_attr=True,
        create_using=nx.DiGraph(),
    )

    for _, _, attributes in graph.edges(data=True):
        attributes["distance"] = 1 / attributes["weight"]

    return graph


def _detect_communities(graph):
    undirected_graph = graph.to_undirected()
    if undirected_graph.number_of_edges():
        communities = list(
            community.greedy_modularity_communities(
                undirected_graph, weight="weight"
            )
        )
    else:
        communities = [{node} for node in undirected_graph.nodes()]

    community_map = {
        node: community_id
        for community_id, members in enumerate(communities)
        for node in members
    }
    return undirected_graph, communities, community_map


def _calculate_pagerank(graph, alpha=0.85, max_iter=100, tolerance=1e-6):
    node_count = graph.number_of_nodes()
    rank = {node: 1 / node_count for node in graph}
    out_strength = dict(graph.out_degree(weight="weight"))

    for _ in range(max_iter):
        dangling_rank = sum(rank[node] for node, strength in out_strength.items() if strength == 0)
        base_rank = (1 - alpha + alpha * dangling_rank) / node_count
        updated_rank = {node: base_rank for node in graph}

        for source, target, attributes in graph.edges(data=True):
            updated_rank[target] += (
                alpha
                * rank[source]
                * attributes["weight"]
                / out_strength[source]
            )

        error = sum(abs(updated_rank[node] - rank[node]) for node in graph)
        rank = updated_rank
        if error < node_count * tolerance:
            return rank

    raise nx.PowerIterationFailedConvergence(max_iter)


def analyze_network_structure(output_dir=PROJECT_ROOT / "output" / "network"):
    print("Loading edge list...")
    input_file, edges_df, dropped_rows = _load_edges()
    print(f"Using {input_file} ({len(edges_df):,} valid edge records).")
    if dropped_rows:
        print(f"Skipped {dropped_rows:,} rows with a missing source or target.")

    graph = _build_graph(edges_df)
    print(
        f"Graph created with {graph.number_of_nodes():,} nodes and "
        f"{graph.number_of_edges():,} unique directed edges "
        f"({len(edges_df):,} interaction records)."
    )

    print("Calculating node metrics...")
    node_count = graph.number_of_nodes()
    in_degree = dict(graph.in_degree())
    out_degree = dict(graph.out_degree())
    weighted_in_degree = dict(graph.in_degree(weight="weight"))
    weighted_out_degree = dict(graph.out_degree(weight="weight"))
    pagerank = _calculate_pagerank(graph)
    degree_centrality = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(
        graph,
        k=min(500, node_count) if node_count > 2 else None,
        weight="distance",
        seed=42,
    )
    in_closeness = nx.closeness_centrality(graph, distance="distance")
    out_closeness = nx.closeness_centrality(
        graph.reverse(copy=False), distance="distance"
    )

    undirected_graph, communities, community_map = _detect_communities(graph)
    clustering = nx.clustering(undirected_graph, weight="weight")

    nodes_df = pd.DataFrame(
        [
            {
                "Node": node,
                "In-Degree": in_degree[node],
                "Out-Degree": out_degree[node],
                "Total-Degree": in_degree[node] + out_degree[node],
                "Weighted-In-Degree": weighted_in_degree[node],
                "Weighted-Out-Degree": weighted_out_degree[node],
                "PageRank": pagerank[node],
                "Degree-Centrality": degree_centrality[node],
                "Betweenness-Centrality": betweenness[node],
                "In-Closeness-Centrality": in_closeness[node],
                "Out-Closeness-Centrality": out_closeness[node],
                "Weighted-Clustering": clustering[node],
                "Community-ID": community_map[node],
            }
            for node in graph.nodes()
        ]
    ).sort_values(
        ["PageRank", "Weighted-In-Degree"], ascending=[False, False]
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    nodes_df.to_csv(output_path / "network_structural_metrics.csv", index=False)

    internal_interactions = {community_id: 0 for community_id in range(len(communities))}
    for source, target, attributes in graph.edges(data=True):
        source_community = community_map[source]
        if source_community == community_map[target]:
            internal_interactions[source_community] += attributes["weight"]

    community_rows = []
    for community_id, members in enumerate(communities):
        member_metrics = nodes_df[nodes_df["Node"].isin(members)]
        community_rows.append(
            {
                "Community-ID": community_id,
                "Node-Count": len(members),
                "Internal-Interaction-Records": internal_interactions[community_id],
                "Top-PageRank-Node": member_metrics.iloc[0]["Node"],
                "Top-PageRank": member_metrics.iloc[0]["PageRank"],
            }
        )
    pd.DataFrame(community_rows).to_csv(
        output_path / "network_communities.csv", index=False
    )

    weak_components = list(nx.weakly_connected_components(graph))
    strong_components = list(nx.strongly_connected_components(graph))
    largest_weak_component = max((len(component) for component in weak_components), default=0)
    reciprocity = nx.reciprocity(graph)
    summary = {
        "Input file": input_file.name,
        "Nodes": node_count,
        "Unique directed edges": graph.number_of_edges(),
        "Interaction records": len(edges_df),
        "Repeated interaction records": len(edges_df) - graph.number_of_edges(),
        "Self-loops": nx.number_of_selfloops(graph),
        "Isolates": len(list(nx.isolates(graph))),
        "Directed density": nx.density(graph),
        "Reciprocity": reciprocity if reciprocity is not None else 0.0,
        "Weakly connected components": len(weak_components),
        "Largest weak component nodes": largest_weak_component,
        "Largest weak component share": largest_weak_component / node_count,
        "Strongly connected components": len(strong_components),
        "Average weighted clustering": nx.average_clustering(
            undirected_graph, weight="weight"
        ),
        "Communities": len(communities),
        "Weighted modularity": (
            community.modularity(undirected_graph, communities, weight="weight")
            if undirected_graph.number_of_edges()
            else 0.0
        ),
        "Dropped rows missing endpoints": dropped_rows,
    }
    pd.DataFrame([{"Metric": key, "Value": value} for key, value in summary.items()]).to_csv(
        output_path / "network_summary.csv", index=False
    )

    if "Policy categories" in edges_df.columns:
        policy_summary = (
            edges_df.groupby("Policy categories", dropna=False)
            .agg(InteractionRecords=(SOURCE_COLUMN, "size"))
            .reset_index()
            .sort_values("InteractionRecords", ascending=False)
        )
        if SENTIMENT_COLUMN in edges_df.columns:
            sentiment_summary = (
                edges_df.groupby("Policy categories", dropna=False)[SENTIMENT_COLUMN]
                .mean()
                .rename("MeanSentiment")
                .reset_index()
            )
            policy_summary = policy_summary.merge(
                sentiment_summary, on="Policy categories", how="left"
            )
        policy_summary.to_csv(
            output_path / "network_policy_summary.csv", index=False
        )

    print("Generating visualization...")
    top_nodes = nodes_df.head(min(100, node_count))["Node"].tolist()
    subgraph = graph.subgraph(top_nodes)
    positions = nx.spring_layout(subgraph, weight="weight", seed=42)
    node_colors = [community_map[node] for node in subgraph.nodes()]
    node_sizes = [
        150 + 5000 * pagerank[node] / max(pagerank.values())
        for node in subgraph.nodes()
    ]
    edge_widths = [
        0.4 + 0.35 * graph[source][target]["weight"] ** 0.5
        for source, target in subgraph.edges()
    ]

    figure, axis = plt.subplots(figsize=(14, 10))
    nx.draw_networkx_edges(
        subgraph, positions, ax=axis, alpha=0.2, width=edge_widths, arrows=False
    )
    nx.draw_networkx_nodes(
        subgraph,
        positions,
        ax=axis,
        node_size=node_sizes,
        node_color=node_colors,
        cmap=plt.cm.tab20,
        alpha=0.85,
    )
    labeled_nodes = nodes_df.head(min(10, node_count))["Node"].tolist()
    nx.draw_networkx_labels(
        subgraph,
        positions,
        labels={node: node for node in labeled_nodes},
        ax=axis,
        font_size=8,
    )
    axis.set_title("COVID-19 Tweet Network: Top PageRank Accounts\nColor = detected community")
    axis.axis("off")
    figure.savefig(
        output_path / "network_visualization.png", dpi=300, bbox_inches="tight"
    )
    plt.close(figure)

    print(f"Node metrics saved to '{output_path / 'network_structural_metrics.csv'}'.")
    print(f"Network summary saved to '{output_path / 'network_summary.csv'}'.")
    print(f"Community summary saved to '{output_path / 'network_communities.csv'}'.")
    if "Policy categories" in edges_df.columns:
        print(f"Policy summary saved to '{output_path / 'network_policy_summary.csv'}'.")
    print(f"Visualization saved to '{output_path / 'network_visualization.png'}'.")


if __name__ == "__main__":
    analyze_network_structure()
