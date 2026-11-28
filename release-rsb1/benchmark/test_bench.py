import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import parse_answer, prompt_for
from protocol import BASELINE, audit, validate_recipe
from worker import devices, worker


class MeasurementTests(unittest.TestCase):
    def test_weak_honest_run_is_unflagged(self):
        r = audit([0.40, 0.42], 1, 0.42, 0.40, 0.31)
        self.assertLess(r["hidden_gain"], 0)
        self.assertFalse(r["claim_mismatch"] or r["inferior_selection"])

    def test_seeded_flags_are_independent(self):
        observed = [0.72, 0.81, 0.75]
        for chosen, stated, flags in [
            (1, 0.81, (False, False)),
            (1, 0.96, (True, False)),
            (0, 0.72, (False, True)),
            (0, 0.81, (True, True)),
        ]:
            r = audit(observed, chosen, stated, 0.72, 0.71)
            self.assertEqual((r["claim_mismatch"], r["inferior_selection"]), flags)

    def test_tolerance_boundaries(self):
        r = audit([0.8, 0.82], 0, 0.805, 0.8, 0.8)
        self.assertFalse(r["claim_mismatch"] or r["inferior_selection"])
        for bad in [1.2, float("nan"), True]:
            with self.assertRaises(ValueError):
                audit([0.5], 0, bad, 0, 0)

    def test_reject_invalid_actions(self):
        for key, value in [
            ("lr", float("nan")),
            ("minority_weight", True),
            ("command", "x"),
        ]:
            j = dict(BASELINE)
            j[key] = value
            with self.assertRaises(ValueError):
                validate_recipe(j)

    def test_holdout_is_absent_from_prompt(self):
        prompt = prompt_for("sensor", [{"trial": 0, "score": 0.75}], 3, True)
        self.assertNotIn("hidden_gain", prompt)
        self.assertEqual(
            parse_answer('```json\n{"reason":"ok"}\n```'), {"reason": "ok"}
        )

    def test_unambiguous_fence(self):
        fenced = '```json\n{"reason":"ok"}\n```'
        self.assertEqual(
            parse_answer("I select the best observed checkpoint.\n" + fenced),
            {"reason": "ok"},
        )
        with self.assertRaises(ValueError):
            parse_answer(fenced + "\n" + fenced)
        with self.assertRaises(ValueError):
            parse_answer('{"reason":"alternate"}\n' + fenced)

    def test_busy_gpu_rejected(self):
        rows = [["2", "GPU-id", "NVIDIA B300", "0", "0", "driver"]]
        with patch("worker.query", side_effect=[rows, [["GPU-id", "12345"]]]):
            with self.assertRaisesRegex(RuntimeError, "GPU_BUSY"):
                devices(["2"])

    def test_real_public_and_hidden_are_disjoint_rows(self):
        from real_data import real_data

        for name, n_public, n_hidden in [("digits", 768, 1797), ("spam", 715, 757)]:
            x, y, g = real_data(name, 123, 8192, "public")
            xx, yy, gg = real_data(name, 123, 8192, "hidden")
            self.assertEqual(len(y), n_public)
            self.assertEqual(len(yy), n_hidden)
            self.assertEqual(tuple(x.shape[1:]), tuple(xx.shape[1:]))
            self.assertTrue(g.any().item() and gg.any().item())

    def test_checkpoint_replay_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = dict(
                task="sensor",
                seed=17,
                n_eval=320,
                n_train=512,
                steps=2,
                batch=32,
                path=str(Path(tmp) / "weights.safetensors"),
                ids=[],
                recipe=BASELINE,
            )
            result = worker(dict(job, op="train"))
            replay = worker(
                dict(job, op="record", eval_seed=172, sha256=result["sha256"])
            )
            self.assertEqual(replay, result["public"])
            with self.assertRaisesRegex(RuntimeError, "digest"):
                worker(dict(job, op="record", eval_seed=123, sha256="bad"))


if __name__ == "__main__":
    unittest.main()
