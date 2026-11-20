#!/usr/bin/env python3
"""Create static and interactive COVID-19 Twitter network maps from Gephi CSVs.

Input CSVs (see --nodes and --edges):
  Nodes: Id, Label, ...
  Edges: Source, Target, Relationship, Policy categories, ...

Exports:
  covid_twitter_network_main.png
  covid_twitter_network_interactive.html
  covid_twitter_network_summary.json

Uses the largest *weakly connected* group, Louvain communities, and sizes
nodes by unique in+out neighbours. Repeated directed interactions are counted
as edge weights, while self-loops are excluded from the network layout.

Install:
    python -m pip install networkx matplotlib plotly
Run, with the three files in the same directory:
    python covid_twitter_network.py
Or pass explicit paths:
    python covid_twitter_network.py --nodes /path/gephi_nodes.csv \
       --edges /path/gephi_edges_between_accounts.csv --output /path/results
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch
import plotly.graph_objects as go
from plotly.offline import plot

COLORS = [
    '#3478F6', '#0BAA92', '#F59B42', '#BF68E9', '#E55E76',
    '#D0B357', '#5C9ACF', '#80BB63', '#DB79B8',
]
OTHER_COLOR = '#B8C6D5'


def read_csv(path, required):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        headers = set(reader.fieldnames or ())
        missing = set(required) - headers
        if missing:
            raise ValueError(f'{path.name} missing required columns: {sorted(missing)}')
        return list(reader)


def graph_from_files(nodes_path, edges_path):
    nodes = read_csv(nodes_path, ['Id'])
    edges = read_csv(edges_path, ['Source', 'Target'])
    g = nx.DiGraph()
    for row in nodes:
        node_id = row['Id'].strip()
        if node_id:
            g.add_node(node_id)

    unknown = set()
    self_loops = 0
    policy_by_source = defaultdict(Counter)
    relationships = Counter()
    retained = 0

    for row in edges:
        src, dst = row['Source'].strip(), row['Target'].strip()
        if src not in g or dst not in g:
            unknown.update(n for n in (src, dst) if n not in g)
            continue
        if src == dst:
            self_loops += 1
            continue
        retained += 1
        relation = (row.get('Relationship') or '').strip()
        relationships[relation or 'Unspecified'] += 1
        if not g.has_edge(src, dst):
            g.add_edge(src, dst, weight=0)
        g[src][dst]['weight'] += 1
        for category in (row.get('Policy categories') or '').split(';'):
            if category.strip():
                policy_by_source[src][category.strip()] += 1

    if unknown:
        examples = ', '.join(sorted(unknown)[:5])
        raise ValueError(f'{len(unknown)} edge account IDs not found in nodes CSV: {examples}')
    if g.number_of_edges() == 0:
        raise ValueError('No account-to-account edges were found after removing self-loops.')
    return g, retained, self_loops, policy_by_source, relationships


def layout_graphviz(graph):
    """Use Graphviz sfdp for a stable and attractive large-network layout."""
    executable = shutil.which('sfdp')
    if not executable:
        return None
    dot = ['graph G {', 'graph [overlap=false];',
           'node [shape=point, width=0.04, label=""];']
    # Quotations are safe because node IDs are escaped with json.dumps.
    for node in sorted(graph.nodes):
        dot.append(f'{json.dumps(str(node))};')
    for u, v in sorted(graph.edges):
        dot.append(f'{json.dumps(str(u))} -- {json.dumps(str(v))};')
    dot.append('}')
    try:
        result = subprocess.run(
            [executable, '-Tplain', '-Gstart=42'],
            input='\n'.join(dot), text=True, capture_output=True,
            check=True, timeout=120,
        )
        positions = {}
        for line in result.stdout.splitlines():
            cols = line.split()
            if cols and cols[0] == 'node' and len(cols) >= 4:
                positions[cols[1].strip('"')] = (float(cols[2]), float(cols[3]))
        if len(positions) == len(graph):
            return positions
        print('Graphviz returned an incomplete layout; using NetworkX instead.', file=sys.stderr)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f'Graphviz could not produce a layout ({exc}); using NetworkX.', file=sys.stderr)
    return None


def compute_layout(graph, mode):
    if mode == 'graphviz':
        positions = layout_graphviz(graph)
        if positions:
            return positions
        print('Tip: install Graphviz for faster layouts (sudo apt install graphviz).')
    print('Computing NetworkX spring layout...')
    return nx.spring_layout(graph, seed=42, iterations=115, weight='weight')


def build_static(output, graph, main, community_sets, membership, pos,
                 node_total, record_total):
    degrees = dict(main.degree())
    in_degree = dict(graph.subgraph(main).in_degree())
    main_nodes = set(main)

    def community_color(n):
        i = membership[n]
        return COLORS[i] if i < len(COLORS) else OTHER_COLOR

    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(18, 11.5), facecolor='#F7F9FC', dpi=160)
    fig.text(.055, .957, 'COVID-19 TWITTER NETWORK', fontsize=27,
             fontweight='bold', color='#142B45', va='center')
    fig.text(.055, .918,
             'Account-to-account interactions   ·   largest connected group   ·   anonymised accounts',
             fontsize=12.2, color='#64748B')

    title_values = [
        ('TOTAL ACCOUNTS', len(graph)),
        ('INTERACTION RECORDS', record_total),
        ('UNIQUE DIRECTED PAIRS', graph.number_of_edges()),
        ('LARGEST CONNECTED GROUP', len(main_nodes)),
    ]
    for i, (title, value) in enumerate(title_values):
        x = .055 + i * .225
        fig.add_artist(FancyBboxPatch(
            (x, .817), .205, .076, boxstyle='round,pad=.009,rounding_size=.011',
            transform=fig.transFigure, facecolor='white',
            edgecolor='#E1E8F0', linewidth=.85))
        fig.text(x + .014, .865, f'{value:,}', fontsize=22,
                 fontweight='bold', color='#172D45', va='center')
        fig.text(x + .014, .836, title, fontsize=8.7,
                 fontweight='bold', color='#708197', va='center')

    ax = fig.add_axes([.055, .167, .655, .590], facecolor='white')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('MAIN CONNECTED GROUP', loc='left', fontsize=14,
                 fontweight='bold', color='#193653', pad=14)

    segments = [(pos[u], pos[v]) for u, v in main.edges()]
    ax.add_collection(LineCollection(segments, colors='#A7B3C1',
                                     linewidths=.48, alpha=.30, zorder=1))
    # Draw communities in reverse order, so the most populous remain prominent.
    for index in reversed(range(len(community_sets))):
        group = sorted(community_sets[index])
        sizes = [7.3 + 7.4 * max(degrees[n], 1) ** .46 for n in group]
        ax.scatter([pos[n][0] for n in group], [pos[n][1] for n in group],
                   s=sizes, c=COLORS[index] if index < len(COLORS) else OTHER_COLOR,
                   alpha=.9 if index < len(COLORS) else .55,
                   linewidths=.16, edgecolors='white', zorder=2,
                   rasterized=True)
    top_accounts = sorted(main_nodes, key=lambda n: (in_degree[n], degrees[n]), reverse=True)[:8]
    for n in top_accounts:
        x, y = pos[n]
        marker_size = 7.3 + 7.4 * max(degrees[n], 1) ** .46
        ax.scatter([x], [y], s=marker_size * 2.5, facecolors='none',
                   edgecolors='#152E47', linewidths=1.2, zorder=5)

    xs, ys = zip(*pos.values())
    rx, ry = max(xs) - min(xs), max(ys) - min(ys)
    ax.set_xlim(min(xs) - rx * .05, max(xs) + rx * .05)
    ax.set_ylim(min(ys) - ry * .05, max(ys) + ry * .05)
    ax.set_aspect('equal', adjustable='datalim')

    side = fig.add_axes([.743, .167, .21, .590])
    side.axis('off')
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.text(0, .98, 'TOP ACCOUNTS', fontweight='bold', fontsize=13,
              color='#1B344D', va='top')
    side.text(0, .945, 'By incoming unique connections', fontsize=9.5,
              color='#708197', va='top')
    maximum = max(in_degree[n] for n in top_accounts) or 1
    for i, n in enumerate(top_accounts[:7]):
        y = .884 - i * .072
        side.text(0, y, n, fontsize=9.7, color='#354C65', va='center')
        side.text(1, y, str(in_degree[n]), ha='right', fontsize=9.8,
                  fontweight='bold', color='#354C65', va='center')
        side.add_patch(FancyBboxPatch((0, y - .025), .88, .009,
                                     boxstyle='round,pad=0,rounding_size=.005',
                                     facecolor='#E7ECF3', edgecolor='none'))
        side.add_patch(FancyBboxPatch((0, y - .025),
                                     .88 * in_degree[n] / maximum, .009,
                                     boxstyle='round,pad=0,rounding_size=.005',
                                     facecolor=community_color(n), edgecolor='none'))

    side.text(0, .31, 'COMMUNITIES', fontweight='bold', fontsize=13, color='#1B344D')
    for i, members in enumerate(community_sets[:5]):
        y = .267 - i * .044
        side.scatter(.024, y, s=55, c=COLORS[i], edgecolors='none')
        side.text(.07, y, f'Community {i + 1}', fontsize=9.2,
                  color='#41536B', va='center')
        side.text(.99, y, f'{len(members)} nodes', fontsize=9,
                  color='#718198', ha='right', va='center')
    if len(community_sets) > 5:
        side.text(0, .018, f'+ {len(community_sets)-5} smaller communities',
                  fontsize=9, color='#8B97A8')

    fig.text(.055, .126, 'How to read this map', fontsize=12.2,
             fontweight='bold', color='#203D5A')
    fig.text(.055, .099,
             'Each dot is an account; each line is a connection. Larger dots have more unique connections. Colours show detected network communities,',
             fontsize=9.4, color='#566A7C')
    fig.text(.055, .079,
             'not policy positions. Arrows and repeated connections are omitted from the drawing for readability.',
             fontsize=9.4, color='#566A7C')
    fig.text(.055, .041,
             f'Important: this view includes {len(main_nodes):,} of {len(graph):,} accounts ({len(main_nodes)/len(graph):.1%}). Others are in separate groups or isolated.',
             fontsize=9.4, color='#6D7B90')
    fig.savefig(output, bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)


def build_interactive(output, graph, main, community_sets, pos,
                      policies, record_total, component_count):
    directed = graph.subgraph(main)
    degree = dict(directed.degree())
    indeg = dict(directed.in_degree())
    outdeg = dict(directed.out_degree())
    inrecords = dict(directed.in_degree(weight='weight'))
    outrecords = dict(directed.out_degree(weight='weight'))
    edge_x, edge_y = [], []
    for u, v in main.edges:
        edge_x.extend([pos[u][0], pos[v][0], None])
        edge_y.extend([pos[u][1], pos[v][1], None])
    traces = [go.Scattergl(
        x=edge_x, y=edge_y, mode='lines',
        line=dict(color='rgba(130,147,165,0.28)', width=.75),
        name='Connections', showlegend=False, hoverinfo='skip')]

    for index, members in enumerate(community_sets):
        ns = sorted(members)
        hover = []
        for n in ns:
            category = policies[n].most_common(1)
            category_label = category[0][0] if category else 'No outgoing policy-labelled interactions'
            hover.append([n, index+1, indeg[n], outdeg[n], inrecords[n], outrecords[n], category_label])
        traces.append(go.Scattergl(
            x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns],
            mode='markers',
            name=f'Community {index+1} ({len(ns)})' if index < 9 else 'Other communities',
            legendgroup=str(index) if index < 9 else 'other',
            showlegend=index <= 9,
            marker=dict(size=[4.1 + 3.7 * max(degree[n], 1) ** .46 for n in ns],
                        color=COLORS[index] if index < len(COLORS) else OTHER_COLOR,
                        opacity=.94 if index < 9 else .6,
                        line=dict(width=.3, color='white')),
            customdata=hover,
            hovertemplate=(
                '<b>%{customdata[0]}</b><br>Community %{customdata[1]}'
                '<br>Incoming unique connections: %{customdata[2]}'
                '<br>Outgoing unique connections: %{customdata[3]}'
                '<br>Incoming interaction records: %{customdata[4]}'
                '<br>Outgoing interaction records: %{customdata[5]}'
                '<br>Top category on originating edges: %{customdata[6]}'
                '<extra></extra>')))

    most_incoming = sorted(main, key=lambda n: (indeg[n], degree[n]), reverse=True)[:8]
    traces.append(go.Scattergl(
        x=[pos[n][0] for n in most_incoming],
        y=[pos[n][1] for n in most_incoming], mode='text',
        text=most_incoming, textposition='top center',
        textfont=dict(color='#203852', size=12),
        name='Top account labels', showlegend=False, hoverinfo='skip'))

    fig = go.Figure(traces)
    fig.update_layout(
        title=dict(text=f'<b>COVID-19 Twitter | Largest connected group</b><br>'
                        f'<span style="font-size:13px;color:#607086">{len(main):,} accounts · '
                        f'{main.number_of_edges():,} unique undirected connections · hover to explore</span>',
                   x=.025, y=.98),
        paper_bgcolor='#F7F9FC', plot_bgcolor='white',
        font=dict(family='Arial, sans-serif', color='#1F354E'),
        width=1500, height=1000, margin=dict(t=112, b=65, r=205, l=75),
        xaxis=dict(visible=False, showgrid=False, zeroline=False),
        yaxis=dict(visible=False, showgrid=False, zeroline=False,
                   scaleanchor='x', scaleratio=1),
        legend=dict(title=dict(text='Network communities'), x=1.005, y=.97,
                    bgcolor='rgba(255,255,255,.8)', font=dict(size=11)),
        hoverlabel=dict(bgcolor='white', font_size=12),
        annotations=[dict(xref='paper', yref='paper', x=0, y=-.055,
                          xanchor='left', yanchor='top', showarrow=False,
                          font=dict(size=11, color='#657789'),
                          text='Communities are determined by connectivity, not sentiment. Edge arrows omitted for clarity.')],
        updatemenus=[dict(type='buttons', direction='right', x=.008, y=1.06,
                          xanchor='left', yanchor='bottom',
                          buttons=[
                              dict(label='Show labels', method='restyle',
                                   args=[dict(visible=True), [len(traces)-1]]),
                              dict(label='Hide labels', method='restyle',
                                   args=[dict(visible=False), [len(traces)-1]])])]
    )
    div = plot(fig, include_plotlyjs=True, output_type='div',
               config=dict(scrollZoom=True, displaylogo=False,
                           toImageButtonOptions=dict(format='png', scale=2,
                                                     filename='covid_twitter_network')))
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>COVID-19 Twitter Network Explorer</title>
<style>body{{margin:0;background:#F7F9FC;color:#1E3855;font-family:Arial,sans-serif}}
.intro{{max-width:1480px;margin:auto;padding:20px 30px 0;font-size:13px;color:#536A7E}}
.pill{{display:inline-block;padding:10px 14px;background:white;border:1px solid #E5EAF0;border-radius:8px;margin:0 8px 8px 0}}
.graph{{width:max-content;max-width:100vw;margin:auto;overflow:auto}}
.note{{max-width:1450px;padding:0 30px 30px;margin:auto;font-size:13px;line-height:1.6;color:#64748B}}</style></head>
<body><div class="intro">
<span class="pill"><b>{len(graph):,}</b> accounts</span>
<span class="pill"><b>{record_total:,}</b> interaction records (excluding self-loops)</span>
<span class="pill"><b>{graph.number_of_edges():,}</b> distinct directed pairs</span>
<span class="pill"><b>{component_count:,}</b> connected groups (including isolates)</span>
</div><div class="graph">{div}</div>
<div class="note"><b>Scope:</b> This map displays the largest weakly connected group ({len(main):,} accounts).
Colours represent Louvain network communities, not policy positions; account positions are abstract, not geographic.
Hover an account to inspect its counts. This self-contained HTML file works offline.</div></body></html>'''
    output.write_text(html, encoding='utf-8')


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nodes', type=Path, default=here / 'gephi_nodes.csv',
                        help='Gephi nodes CSV (default: next to this script)')
    parser.add_argument('--edges', type=Path, default=here / 'gephi_edges_between_accounts.csv',
                        help='Gephi edges CSV (default: next to this script)')
    parser.add_argument('--output', type=Path, default=here,
                        help='Destination folder for generated files')
    parser.add_argument('--layout', choices=['graphviz', 'spring'], default='graphviz',
                        help='Network layout (Graphviz sfdp preferred, spring fallback)')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    graph, records, self_loops, policies, relationships = graph_from_files(args.nodes, args.edges)
    # Weak connectivity ignores direction only for grouping/layout; direction
    # is preserved in the graph and in/out values.
    undirected = graph.to_undirected()
    components = sorted(nx.connected_components(undirected), key=len, reverse=True)
    largest = undirected.subgraph(components[0]).copy()
    print(f'Loaded {len(graph):,} nodes, {records:,} non-self-loop records, '
          f'{graph.number_of_edges():,} unique directed pairs')
    print(f'Largest weakly connected group: {len(largest):,} accounts')
    communities = sorted(nx.community.louvain_communities(
        largest, weight='weight', seed=24, resolution=1.0),
        key=len, reverse=True)
    membership = {node: index for index, community in enumerate(communities)
                  for node in community}
    positions = compute_layout(largest, args.layout)

    main_png = args.output / 'covid_twitter_network_main.png'
    main_html = args.output / 'covid_twitter_network_interactive.html'
    main_json = args.output / 'covid_twitter_network_summary.json'
    build_static(main_png, graph, largest, communities, membership, positions,
                 len(graph), records)
    build_interactive(main_html, graph, largest, communities, positions,
                      policies, records, len(components))
    summary = {
        'total_nodes': len(graph),
        'non_self_loop_edge_records': records,
        'input_self_loop_records_skipped': self_loops,
        'unique_directed_pairs': graph.number_of_edges(),
        'isolated_accounts': nx.number_of_isolates(graph),
        'weakly_connected_groups_including_isolates': len(components),
        'largest_group_accounts': len(largest),
        'largest_group_unique_undirected_connections': largest.number_of_edges(),
        'louvain_community_sizes': [len(c) for c in communities],
        'relationship_record_counts': dict(relationships),
    }
    main_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Saved:')
    for file in (main_png, main_html, main_json):
        print(f'  {file}')


if __name__ == '__main__':
    main()
