"""Synthetic-data checks; no competition data or LightGBM required."""
import unittest

import numpy as np
import pandas as pd

from reproduce_final import create_artifact_features, make_matrices, rank_blend, run_cv


class TestFinalPipeline(unittest.TestCase):
    def setUp(self):
        n = 60
        self.y = pd.Series(np.arange(n) % 2)
        self.train = pd.DataFrame({
            "id": np.arange(n), "Will_Buy_EV": self.y.map({0: "No", 1: "Yes"}),
            "Annual_Income_USD": 50000 + np.arange(n) * 1000,
            "Daily_Commute_km": 5 + np.arange(n) / 10,
            "Number_of_Cars_Owned": 1, "Charging_Stations_Near_Home": 2,
            "Charging_Stations_Near_Work": 1, "Environmental_Concern_Level": 3,
            "Range_Anxiety_Level": 2, "Subsidy_Available": "Yes",
            "Home_Charging_Possible": "Yes",
        })
        self.test = self.train.iloc[:6].drop(columns="Will_Buy_EV").copy()
        self.test["id"] += 1000
        self.test["Annual_Income_USD"] += 900000

    def test_unseen_group_uses_outer_prior(self):
        a, b, c, d, e, f = create_artifact_features(
            self.train, self.test, self.test, self.y, include_commute=True)
        self.assertEqual(a.shape, (60, 8))
        self.assertTrue(np.allclose(a["TE_Income_Exact"], 0.5))
        self.assertTrue(np.allclose(b["TE_Income_Exact"], self.y.mean()))
        self.assertTrue(np.allclose(c["TE_Income_Exact"], self.y.mean()))
        self.assertTrue((e["FREQ_Income_Exact"] == 0).all())
        self.assertTrue((f["FREQ_Income_Exact"] == 0).all())

    def test_feature_schema(self):
        for v2, keys in [(False, 4), (True, 8)]:
            mats = make_matrices(self.train.iloc[:50], self.train.iloc[50:],
                                 self.test, self.y.iloc[:50], 1, v2)
            self.assertEqual([len(m) for m in mats], [50, 10, 6])
            self.assertTrue(all(list(m.columns) == list(mats[0].columns) for m in mats))
            self.assertNotIn("id", mats[0].columns)
            self.assertNotIn("Will_Buy_EV", mats[0].columns)
            self.assertEqual(sum(c.startswith("TE_") for c in mats[0].columns), keys)
            self.assertEqual(sum(c.startswith("FREQ_") for c in mats[0].columns), keys)

    def test_cv_independent_buffers(self):
        # Deliberately different synthetic predictions, no trained model.
        def fake_fit(xt, xv, xs, yt, yv, fold):
            v2 = "TE_Commute_Exact" in xt
            return np.full(len(xv), 0.8 if v2 else 0.2), np.full(len(xs), 0.6 if v2 else 0.3)
        v1, t1 = run_cv(self.train, self.test, self.y, False, fake_fit)
        v2, t2 = run_cv(self.train, self.test, self.y, True, fake_fit)
        self.assertTrue(np.allclose(v1, 0.2))
        self.assertTrue(np.allclose(v2, 0.8))
        self.assertTrue(np.allclose(t1, 0.3))
        self.assertTrue(np.allclose(t2, 0.6))

    def test_rank_blend(self):
        np.testing.assert_allclose(rank_blend([1, 2], [2, 1]), [0.825, 0.675])
        with self.assertRaises(ValueError):
            rank_blend([1], [1, 2])


if __name__ == "__main__":
    unittest.main()
