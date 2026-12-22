"""Headless run of the Streamlit app against the bundled boundaries and legacy statistics."""
import os
import unittest

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "src", "app.py")


class AppSmokeTest(unittest.TestCase):
    def run_app(self, district=None, compare=None):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        if district:
            at.sidebar.selectbox[0].set_value(district).run()
        if compare:
            box = next(b for b in at.selectbox if b.label == "Compare with another district")
            box.set_value(compare).run()
        return at

    def test_default_page_renders_without_errors(self):
        at = self.run_app()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertIsNone(at.sidebar.selectbox[0].value)
        self.assertIn("India Overview", " ".join(m.value for m in at.markdown))

    def test_selecting_and_clearing_district(self):
        at = self.run_app(district="Agra")
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(at.sidebar.selectbox[0].value, "Agra")
        self.assertIn("Risk rank", " ".join(m.value for m in at.markdown))

        at.sidebar.selectbox[0].set_value(None).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertIsNone(at.sidebar.selectbox[0].value)
        self.assertIn("India Overview", " ".join(m.value for m in at.markdown))

    def test_highest_risk_district_is_rank_one_and_exceeds_others(self):
        import pandas as pd

        df = pd.read_csv(os.path.join(ROOT, "src", "district_stats.csv"))
        top = df.sort_values("sprawl_risk", ascending=False).iloc[0]["d_name"]
        at = self.run_app(district=top)
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("1 of 640 districts", text)
        self.assertNotIn("higher risk than 0%", text)  # the old, inverted percentile

    def test_shared_names_are_selectable_separately(self):
        at = self.run_app()
        options = set(at.sidebar.selectbox[0].options)
        self.assertIn("Bilaspur (Chhattisgarh)", options)
        self.assertIn("Bilaspur (Himachal Pradesh)", options)
        self.assertNotIn("Bilaspur", options)

    def test_comparison_mode(self):
        at = self.run_app(district="Agra", compare="Pune")
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertIn("Comparative Analysis", " ".join(m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
