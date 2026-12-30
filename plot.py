"""Render the two-dimensional PCA view and the model comparison from a projection JSON."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(view, output):
    plt.rcParams.update({'svg.hashsalt': 'wheat-seeds', 'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#b9c6cf',
                         'axes.labelcolor': '#384857', 'xtick.color': '#384857',
                         'ytick.color': '#384857', 'text.color': '#142e43'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained',
                                      gridspec_kw={'width_ratios': [1.25, 1]})
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(color='#e1e8ec', linewidth=.75, axis='y')
    left.set_title('Three clusters in the PCA projection', loc='left', weight='bold', pad=15)
    for n, (color, marker) in enumerate(zip(['#006e6c', '#b94e1f', '#414294'], ['o', '^', 's']), 1):
        points = [p for p in view['points'] if p['cluster'] == n]
        left.scatter([p['x'] for p in points], [p['y'] for p in points], s=33,
                     marker=marker, facecolor=color, edgecolor='white', linewidth=.5,
                     alpha=.85, label=f'Group {n}')
    pc1, pc2 = view['explained_variance_ratio']
    left.set(xlabel=f'PC1 ({pc1:.1%} of variance)', ylabel=f'PC2 ({pc2:.1%})')
    left.legend(frameon=False, ncol=3, loc='upper center', fontsize=9, columnspacing=1)
    left.margins(y=.18)
    right.set_title('Separation by cluster count', loc='left', weight='bold', pad=15)
    scores = view['silhouette']
    ks = view['k']
    right.plot(ks, scores, color='#006e6c', marker='o', linewidth=2)
    best = scores.index(max(scores))
    right.annotate(f'Best at k = {ks[best]}', (ks[best], scores[best]), xytext=(12, 4),
                   textcoords='offset points', color='#006e6c', weight='bold')
    right.set(xlabel='Number of clusters', ylabel='Mean silhouette score', xticks=ks)
    right.margins(y=.18)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format='svg', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('view', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.view.resolve() == args.output.resolve() or args.output.suffix.lower() != '.svg':
        parser.error('Choose a separate SVG output file')
    plot(json.loads(args.view.read_text(encoding='utf-8')), args.output)
