"""Data-free protocol checks. All inputs are generated inside these tests."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from asr_conf import prepare, prompts
from asr_conf.evaluate import integrate_draws, matched_weights, measure


class Representations(unittest.TestCase):
    def test_thresholds_statistics_and_paired_draw(self):
        probs = [.1, .5, .55, .8, .9]
        seq = [(f"SYNTH_{i}", p) for i, p in enumerate(probs)]
        stats = prompts.features([seq])
        expected = [.57, np.sqrt(sum((p - .57) ** 2 for p in probs) / 5), .26, .5, .2, .6, .8]
        np.testing.assert_allclose([stats[k] for k in prompts.CONFIDENCE], expected)
        texts = prompts.render("P3", [(1, "SYNTH_REC-P301", "SYNTH_Q", seq)], stats, "train")
        prefix, body = texts["G3"].rsplit("\nTranscript: ", 1)
        shuffled, moved = texts["G4_0"].rsplit("\nTranscript: ", 1)
        self.assertEqual(body, "SYNTH_0 [very-low] SYNTH_1 [low] SYNTH_2 [low] SYNTH_3 SYNTH_4")
        self.assertEqual(moved, "SYNTH_0 SYNTH_1 [low] SYNTH_2 SYNTH_3 [very-low] SYNTH_4 [low]")
        self.assertEqual(prefix, shuffled)
        self.assertEqual(prefix.splitlines()[-1], prompts.GUIDE)
        self.assertTrue(prefix.startswith("Task: Speak & Improve Part 3 (Opinion Presentation)\nPrompt: SYNTH_Q\n"))
        for condition in ("G3", "G4_0", "G4_1", "G4_2"):
            words = texts[condition].rsplit("\nTranscript: ", 1)[1].split()
            self.assertEqual([w for w in words if w not in prompts.TAGS], [w for w, _ in seq])
        self.assertEqual(texts["G2"].count("ASR confidence summary:"), 1)
        self.assertNotIn(prompts.GUIDE, texts["G2"])
        self.assertNotIn("ASR confidence summary:", texts["G1"])

    def test_label_free_application_and_listed_recordings(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            corpus, out = root / "corpus" / "reference-materials", root / "private"
            for folder in ("flists.flac", "pre-norm", "sla-marks", "annotations"):
                (corpus / folder).mkdir(parents=True)
            for split in ("train", "eval"):
                annotations = []
                sid = f"SYNTH_{split.upper()}"
                for part in prompts.PARTS:
                    filenames, lines = [], []
                    numbers = [10, 2] if part in ("P1", "P5") else [1]
                    for number in numbers:
                        rid = f"{sid}-{part}{number:02}"
                        filenames.append(f"{rid}\t{rid}.flac")
                        annotations.append({"File-id": rid, "Question": {"text": f"SYNTH_Q{number}"}})
                        if split == "train" or part != "P3" and number != 10:
                            lines.extend([f"{rid} 1 0.22 0.10 SYNTH_LATE 0.8",
                                          f"{rid} 1 0.10 0.10 SYNTH_EARLY 0.2"])
                    stem = f"{split}-sla-{part}"
                    (corpus / "flists.flac" / f"{stem}.tsv").write_text("\n".join(filenames))
                    (corpus / "pre-norm" / f"{stem}.ctm").write_text("\n".join(lines))
                    if split == "train":
                        (corpus / "sla-marks" / f"{stem}.tsv").write_text(f"{sid}\t3.5")
                folder = corpus / "annotations"
                (folder / f"{split}-notrans-quesonly.json").write_text(json.dumps({"files": annotations}))
                if split == "train":
                    (folder / "train-trans-ref.json").write_text('{"files":[]}')
                args = ["prepare", "--corpus", str(corpus), "--output", str(out), "--split", split,
                        "--allow-subset"]
                with patch.object(sys, "argv", args):
                    prepare.main()
            rows = {r["part"]: r for r in map(json.loads, (out / "eval.jsonl").read_text().splitlines())}
            self.assertTrue(all("gold" not in row for row in rows.values()))
            self.assertEqual(rows["P1"]["features"]["n_recordings"], 2)
            self.assertEqual(rows["P1"]["features"]["n_nonempty_recordings"], 1)
            self.assertEqual(rows["P1"]["texts"]["G1"], "Task: Speak & Improve Part 1\n"
                             "Q2\nPrompt: SYNTH_Q2\nTranscript: SYNTH_EARLY SYNTH_LATE\n\n"
                             "Q10\nPrompt: SYNTH_Q10\nTranscript: [no speech recognized]")
            self.assertEqual(rows["P3"]["features"]["word_count"], 0)
            self.assertEqual(rows["P3"]["features"]["mean_prob"], .5)
            self.assertEqual(rows["P3"]["texts"]["G3"], rows["P3"]["texts"]["G4_2"])


class PairedStatistics(unittest.TestCase):
    def test_losses_are_integrated_across_draws_and_resampled_by_submission(self):
        y = np.array([2., 3., 4., 5.])
        draws = [y + 1., y - 1., y]
        weights = matched_weights(len(y))
        self.assertEqual(weights.shape, (10001, 4))
        np.testing.assert_array_equal(weights, matched_weights(len(y)))
        np.testing.assert_array_equal(weights.sum(axis=1), np.full(10001, len(y)))
        pooled = integrate_draws([measure(y, p, weights) for p in draws])
        np.testing.assert_allclose(pooled[:, 0], np.sqrt(2 / 3))
        np.testing.assert_allclose(pooled[:, 1], 2 / 3)
        self.assertEqual(measure(y, np.mean(draws, axis=0), weights)[0, 0], 0.)


if __name__ == "__main__":
    unittest.main()
