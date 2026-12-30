"""Cluster seven wheat measurements, then compare the result with variety labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FEATURES = ('area', 'perimeter', 'compactness', 'kernel_length',
            'kernel_width', 'asymmetry', 'groove_length')
CANDIDATES = range(2, 11)


def load_data(path):
    """Read the headerless, whitespace-delimited Seeds file without inferring column names."""
    matrix = np.loadtxt(path, ndmin=2, comments=None, encoding='utf-8-sig')
    if matrix.shape[1] != len(FEATURES) + 1:
        raise ValueError('Expected seven measurements and one variety label')
    if not np.isfinite(matrix).all():
        raise ValueError('All values must be finite')
    if not np.isin(matrix[:, -1], [1, 2, 3]).all():
        raise ValueError('Expected variety codes 1, 2 or 3')
    return matrix[:, :-1], matrix[:, -1].astype(int)


def fit_clusters(features):
    """Compare k on the full feature space. Reserve the PCA projection for display."""
    if len(features) <= max(CANDIDATES) or len(np.unique(features, axis=0)) < max(CANDIDATES):
        raise ValueError('Need at least 11 rows and 10 distinct measurements for this k sweep')
    with threadpool_limits(limits=1):
        scaled = StandardScaler().fit_transform(features)
        sweep = []
        for k in CANDIDATES:
            model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled)
            sweep.append(dict(k=k, inertia=float(model.inertia_),
                              silhouette=float(silhouette_score(scaled, model.labels_))))
            if k == 3:
                # Give the three-cluster comparison stable names by increasing kernel area.
                order = np.argsort(model.cluster_centers_[:, 0])
                groups = np.argsort(order)[model.labels_] + 1
        pca = PCA(n_components=2, svd_solver='full')
        xy = pca.fit_transform(scaled)
    return sweep, groups, xy, pca.explained_variance_ratio_.tolist()


def analyze(features, varieties):
    sweep, groups, xy, ratios = fit_clusters(features)
    profiles = []
    for cluster in (1, 2, 3):
        mask = groups == cluster
        means = features[mask].mean(axis=0).round(5).tolist()
        counts = np.bincount(varieties[mask], minlength=4)[1:].tolist()
        profiles.append(dict(cluster=cluster, size=int(mask.sum()), means=dict(zip(FEATURES, means)),
                             variety_counts=counts))
    ari = float(adjusted_rand_score(varieties, groups))
    best = max(sweep, key=lambda row: row['silhouette'])
    report = dict(samples=len(features), sweep=sweep, best_silhouette_k=best['k'],
                  comparison_k=3, adjusted_rand_index=ari, clusters=profiles,
                  explained_variance_ratio=ratios)
    view = {field: [row[field] for row in sweep] for field in ('k', 'inertia', 'silhouette')}
    view.update(explained_variance_ratio=ratios, adjusted_rand_index=ari,
                points=[dict(x=round(float(x), 4), y=round(float(y), 4),
                             cluster=int(c), variety=int(v))
                        for (x, y), c, v in zip(xy, groups, varieties, strict=True)])
    return report, view


def write_json(path, obj, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=indent, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--output', type=Path, default=Path('runs/metrics.json'))
    parser.add_argument('--view', type=Path, help='Write a separate projection for visualization')
    args = parser.parse_args()
    targets = [p.resolve() for p in (args.data, args.output, args.view) if p is not None]
    if len(set(targets)) != len(targets):
        parser.error('Input and output paths must be distinct')
    report, view = analyze(*load_data(args.data))
    write_json(args.output, report, indent=2)
    if args.view:
        write_json(args.view, view)
    print(f"Samples {report['samples']} | Best silhouette k={report['best_silhouette_k']} | "
          f"Adjusted Rand index for k=3 {report['adjusted_rand_index']:.4f}")


if __name__ == '__main__':
    main()
