import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.request import Request, urlopen

from stagevocab.library import Library, synthetic
from stagevocab.motion import parse_clip
from stagevocab.movement.onset import onset_analysis
from stagevocab.suggest import Suggestions
from stagevocab.web import make_server


class OnsetDetectionTests(unittest.TestCase):
    def test_same_pose_words_are_separated_only_by_actual_startup_order(self):
        bloom = onset_analysis(synthetic("bloom"))
        left = onset_analysis(synthetic("leftlead"))
        right = onset_analysis(synthetic("rightlead"))
        self.assertEqual(bloom["order"], "together")
        self.assertEqual(left["order"], "left_first")
        self.assertEqual(right["order"], "right_first")
        # The two sequential words share every still pose; the lead wrist flips.
        self.assertNotEqual(left["order"], right["order"])
        for analysis in (bloom, left, right):
            self.assertTrue(all(w["evidence"] == "detected" for w in analysis["wrists"]))

    def test_conclusion_holds_under_whole_clip_tempo_change(self):
        for factor in (0.4, 0.8, 1.5, 2.5):
            record = synthetic("leftlead").record()
            record["frames"] = [
                {"at": int(frame["at"] * factor), "joints": frame["joints"]}
                for frame in record["frames"]
            ]
            analysis = onset_analysis(parse_clip(record))
            self.assertEqual(analysis["order"], "left_first", factor)
            frames = [w["frame"] for w in analysis["wrists"]]
            self.assertEqual(frames, [8, 5])  # frame indexes are tempo-independent.

    def test_insufficient_evidence_names_the_wrist(self):
        record = synthetic("bloom").record()
        for frame in record["frames"]:
            frame["joints"]["right_wrist"] = tuple(record["frames"][0]["joints"]["right_wrist"])
            frame["joints"]["right_elbow"] = tuple(record["frames"][0]["joints"]["right_elbow"])
        analysis = onset_analysis(parse_clip(record))
        self.assertEqual(analysis["order"], "undetermined")
        self.assertIn("右腕", analysis["reason"])
        right = next(w for w in analysis["wrists"] if w["side"] == "right")
        self.assertEqual(right["evidence"], "insufficient")
        self.assertIsNone(right["frame"])
        left = next(w for w in analysis["wrists"] if w["side"] == "left")
        self.assertEqual(left["evidence"], "detected")


class OnsetRankingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.library = Library(Path(self.directory.name) / "onset.sqlite3")
        self.suggestions = Suggestions(self.library)

    def rank(self, word):
        return {row["word"]["id"]: row for row in
                self.suggestions.for_clip(synthetic(word))}

    def test_swapping_lead_hand_reverses_the_onset_family_ordering(self):
        left = self.rank("leftlead")
        right = self.rank("rightlead")
        self.assertEqual(left["leftlead"]["distance"], 0.0)
        self.assertEqual(right["rightlead"]["distance"], 0.0)
        # Opposite startup order is penalised; same-pose simultaneous is closer.
        self.assertLess(left["bloom"]["distance"], left["rightlead"]["distance"])
        self.assertLess(right["bloom"]["distance"], right["leftlead"]["distance"])
        self.assertGreater(left["rightlead"]["onset_penalty"], 0.0)

    def test_every_suggestion_carries_two_original_onset_frames(self):
        for word in ("bloom", "leftlead", "rightlead"):
            row = self.rank(word)[word]
            frames = {w["side"]: w for w in row["onset_frames"]}
            self.assertEqual(set(frames), {"left", "right"})
            for wrist in frames.values():
                self.assertIn(wrist["evidence"], ("detected", "insufficient"))
                if wrist["evidence"] == "detected":
                    self.assertIsInstance(wrist["frame"], int)
                    self.assertIsInstance(wrist["at"], int)


class OnsetHTTPTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "lesson.sqlite3"
        self.server = make_server(self.path, "127.0.0.1", 0)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def stop(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def api(self, path, payload=None):
        options = {} if payload is None else {
            "data": json.dumps(payload).encode(),
            "headers": {"Content-Type": "application/json"},
        }
        with urlopen(Request(self.url + "/api" + path, **options), timeout=3) as response:
            return json.load(response)

    def test_inspection_exposes_per_wrist_onset_and_confirmation_persists_override(self):
        clip_id = self.api("/demos/left-first")["id"]
        inspected = self.api("/clips/" + clip_id)
        onset = inspected["onset"]
        self.assertEqual(onset["order"], "left_first")
        self.assertEqual([w["side"] for w in onset["wrists"]], ["left", "right"])

        # Teacher overrides both onset frames (one-based UI inputs map to zero-based).
        review = self.api("/reviews", {
            "clip_id": clip_id, "word_id": "leftlead", "rationale": "教师核对起动",
            "onset": {"left": 9, "right": 6},
        })
        self.assertEqual(review["onset_frames"], {"left": 9, "right": 6})

        exercise = self.api("/exercises", {"review_id": review["id"]})
        # Replay starts at the earliest confirmed action position.
        self.assertEqual(exercise["start_frame"], 6)
        self.assertEqual(exercise["onset_frames"], {"left": 9, "right": 6})

    def test_review_rejects_out_of_range_onset_frame(self):
        clip_id = self.api("/demos/together")["id"]
        count = len(self.api("/media/" + clip_id)["frames"])
        import urllib.error
        with self.assertRaises(urllib.error.HTTPError) as failure:
            self.api("/reviews", {
                "clip_id": clip_id, "word_id": "bloom", "rationale": "",
                "onset": {"left": count},
            })
        self.assertEqual(failure.exception.code, 400)

    def test_default_confirmation_keeps_detected_frames(self):
        clip_id = self.api("/demos/right-first")["id"]
        review = self.api("/reviews", {
            "clip_id": clip_id, "word_id": "rightlead", "rationale": "",
        })
        detected = self.api("/clips/" + clip_id)["onset"]
        expected = {w["side"]: w["frame"] for w in detected["wrists"]}
        self.assertEqual(review["onset_frames"], expected)


if __name__ == "__main__":
    unittest.main()
