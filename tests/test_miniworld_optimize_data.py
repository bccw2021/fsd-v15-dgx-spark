"""CPU checks for the immutable, whole-date video-branch reserve."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plan_miniworld_optimize_data import HISTORICAL_MANIFESTS, SOURCE_INVENTORY, inspect_history, make_plan


class DataReservationTests(unittest.TestCase):
    def test_candidate_listing_does_not_retire_every_unused_date(self):
        manifest = {"samples": [{"route": "car|2018-01-01--00-00-00", "sample_id": "a", "split": "train"}],
                    "completion": {"rejected_routes": [{"route": "car|2018-01-02--00-00-00"}]},
                    "candidate_order": [{"route": "car|2018-01-03--00-00-00"}]}
        seen, actual, _ = inspect_history([("example", manifest)])
        self.assertEqual(set(seen), {"2018-01-01", "2018-01-02"})
        self.assertEqual(actual, {"train": ["2018-01-01"]})

    def test_historical_plan_is_day_disjoint_and_unused(self):
        sources = [(name, json.loads((ROOT / name).read_text())) for name in HISTORICAL_MANIFESTS]
        seen, _, _ = inspect_history(sources)
        entries = json.loads((ROOT / SOURCE_INVENTORY).read_text())["selected_segments"]
        plan = make_plan(entries, seen)
        days = {p: set(v) for p, v in plan["partition_days"].items()}
        self.assertEqual(len(seen), 44)
        self.assertEqual(len(plan["fresh_days_in_hash_order"]), 45)
        self.assertEqual({p: len(v) for p, v in days.items()}, {"train": 61, "dev": 4, "test": 8})
        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
            self.assertFalse(days[a] & days[b])
        self.assertFalse((days["test"] | days["dev"]) & set(seen))
        self.assertFalse(days["train"] & set(plan["all_original_days"]["val"]))
        for partition, candidates in plan["candidate_order"].items():
            self.assertEqual({r["recording_day"] for r in candidates}, days[partition])
            for date in candidates:
                for route in date["routes"]:
                    self.assertEqual(route["route"].split("|")[1][:10], date["recording_day"])
                    self.assertTrue(all(segment["route"] == route["route"] for segment in route["candidate_segments"]))

    def test_selection_is_independent_of_inventory_order(self):
        entries = [{"route": f"car|2018-01-{i:02d}--00-00-00", "folder": f"segment/{i}", "split": "train"}
                   for i in range(1, 18)]
        self.assertEqual(make_plan(entries, {}), make_plan(list(reversed(entries)), {}))

    def test_actual_budget_preserves_all_reserved_dates(self):
        from prepare_miniworld_optimize_data import select_budget
        run = ROOT / "runs/miniworld-optimize-20261207"
        reservation = json.loads((run / "data-reservation.json").read_text())
        capacity = json.loads((run / "metadata-capacity.json").read_text())
        selected = select_budget(reservation, capacity, 1024)
        for partition, expected in (("train", 1024), ("dev", 32), ("test", 64)):
            rows = [r for r in selected if r["partition"] == partition]
            self.assertEqual(sum(r["windows"] for r in rows), expected)
            self.assertTrue(all(r["windows"] <= 8 for r in rows))
            if partition != "train":
                self.assertEqual({r["recording_day"] for r in rows}, set(reservation["partition_days"][partition]))
        self.assertEqual(len({r["recording_day"] for r in selected if r["partition"] == "train"}), 59)
        folders = [r["entry"]["folder"] for r in selected]
        self.assertEqual(len(set(folders)), len(folders))


if __name__ == "__main__":
    unittest.main()
