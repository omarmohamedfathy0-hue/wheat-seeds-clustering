import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from seeds import analyze, fit_clusters, load_data, write_json


class SeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = np.repeat([1, 2, 3], 15)
        rng = np.random.default_rng(134)
        cls.X = cls.labels[:, None] + rng.normal(0, 0.07, size=(45, 7))
        cls.report, cls.view = analyze(cls.X, cls.labels)

    def test_whitespace_and_columns(self):
        X, y = load_data(io.StringIO('1  2 3 4 5 6 7   2\n4  5 6 7 8 9 10  1'))
        self.assertEqual(X.shape, (2, 7))
        self.assertEqual(y.tolist(), [2, 1])
        self.assertEqual(X[1, -1], 10)

    def test_invalid_input(self):
        for row in ['1 2 3', '1 2 3 4 5 6 7 4', '1 2 3 nan 5 6 7 2', '1 2 3 4 5 6 7 2.5']:
            with self.subTest(row=row), self.assertRaises(ValueError):
                load_data(io.StringIO(row))
        for X in (self.X[:10], np.ones((44, 7))):
            with self.assertRaises(ValueError):
                fit_clusters(X)

    def test_comparison_and_counts(self):
        report = self.report
        self.assertEqual(report['samples'], 45)
        self.assertAlmostEqual(report['adjusted_rand_index'], 1.0)
        self.assertEqual([group['size'] for group in report['clusters']], [15] * 3)
        self.assertEqual([group['variety_counts'] for group in report['clusters']],
                         [[15, 0, 0], [0, 15, 0], [0, 0, 15]])

    def test_hold_labels_out_of_clustering(self):
        altered, view = analyze(self.X, np.tile([1, 2, 3], 15))
        self.assertEqual(altered['sweep'], self.report['sweep'])
        self.assertLess(altered['adjusted_rand_index'], .1)
        for first, second in zip(view['points'], self.view['points'], strict=True):
            for field in ['x', 'y', 'cluster']:
                self.assertEqual(first[field], second[field])

    def test_sweep_and_projection(self):
        self.assertEqual(self.view['k'], list(range(2, 11)))
        self.assertEqual(self.report['best_silhouette_k'], 3)
        self.assertEqual(len(self.view['points']), 45)
        self.assertLessEqual(sum(self.view['explained_variance_ratio']), 1.0)
        self.assertTrue(all(-1 <= v <= 1 for v in self.view['silhouette']))
        self.assertTrue(all(v >= 0 for v in self.view['inertia']))
        self.assertEqual(set(self.view['points'][0]), {'x', 'y', 'cluster', 'variety'})

    def test_report_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'runs' / 'metrics.json'
            write_json(path, self.report)
            self.assertEqual(json.loads(path.read_text()), self.report)
            self.assertNotIn('points', self.report)
