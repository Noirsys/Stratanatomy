"""CPU checks for the same comparisons used by the UI and model proofs."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from discovery import Comparison, Example, SHUFFLES, analyze, concordance, permuted_labels, read_piles, stamp, summarize
from discovery_engine import ChatPrompt, gpu_slot, run_comparison, run_engine, validate_capture
from discovery_proof import proof_comparison, proof_piles


def paired_examples(size):
    return [Example("common prompt?", f"problem {i}", label) for i in range(size) for label in [1, -1]]


class DiscoveryTest(unittest.TestCase):
    def test_planted_stream_difference_is_real(self):
        comparison = Comparison(paired_examples(80))
        rng = np.random.default_rng(35)
        noise = rng.normal(size=(160, 4, 12)).astype(np.float32)
        planted = noise.copy()
        planted[:, 0, 0] += 5 * comparison.labels
        planted[:, 1, 0] -= 5 * comparison.labels
        result, directions = analyze(comparison, comparison.subsets()["all"], {8: noise, 32: planted})
        self.assertEqual(result["stamp"], "real")
        self.assertEqual(result["layer"], 32)
        self.assertGreater(result["model"]["score"], .95)
        self.assertAlmostEqual(result["words"]["score"], .5)
        self.assertEqual(result["pairs"], 40)
        self.assertEqual(result["pairedGroups"], 40)
        self.assertEqual(directions[32].shape, (12,))
        np.testing.assert_allclose(directions[8], directions[32], atol=1e-7)
        print(f"\nCPU planted {result['stamp']}: {result['model']}, {result['test']}")

    def test_well_sized_null_earns_chance(self):
        comparison = Comparison(paired_examples(128))
        rng = np.random.default_rng(17)
        common = np.repeat(rng.normal(size=(128, 4, 12)), 2, axis=0).astype(np.float32)
        result, _ = analyze(comparison, comparison.subsets()["all"], {8: common})
        self.assertEqual(result["stamp"], "no better than chance")
        self.assertEqual(result["model"]["range"], [.5, .5])
        self.assertEqual(result["pairs"], 64)
        print(f"\nCPU null {result['stamp']}: {result['model']}, {result['test']}")

    def test_layer_location_covers_ties_and_localized_differences(self):
        comparison = Comparison(paired_examples(64))
        rows = comparison.subsets()["all"]
        signal = np.broadcast_to(comparison.labels[:, None, None], (len(rows), 4, 2)).astype(np.float32)
        flat = np.zeros_like(signal)
        for start, regions in ((0, ["first", "middle", "last"]), (30, ["last"])):
            with self.subTest(first_signal_layer=start):
                layers = {layer: signal if layer >= start else flat for layer in range(40)}
                result, _ = analyze(comparison, rows, layers)
                self.assertEqual(result["stamp"], "real")
                self.assertEqual(result["layer"], start)
                self.assertEqual(result["nearTopLayers"], list(range(start, 40)))
                self.assertEqual(result["regions"], regions)
                self.assertEqual(result["layerCvScores"], {layer: 1. if layer >= start else .5 for layer in layers})

    def test_thin_inputs_stop_before_capture(self):
        comparison = Comparison(paired_examples(9))
        provider = Mock(side_effect=AssertionError("No capture should be attempted"))
        metadata, cached = run_comparison(comparison, comparison.subsets(), provider)
        result = metadata["results"]["all"]
        self.assertEqual(result["stamp"], "too few to tell")
        self.assertEqual(result["counts"]["groups"], 9)
        self.assertIsNone(result["model"])
        self.assertIsNone(cached)
        provider.assert_not_called()
        print(f"\nCPU thin {result['stamp']}: {result['counts']}")

    def test_uncertain_result_and_strict_chance_cutoff(self):
        self.assertEqual(stamp({"score": .54, "p": .20, "range": [.45, .60]}), "too few to tell")
        self.assertEqual(stamp({"score": .62, "p": .051, "range": [.58, .68]}), "too few to tell")
        self.assertEqual(stamp({"score": .60, "p": .05, "range": [.51, .69]}), "real")

    def test_reported_range_covers_bootstrap_and_shuffled_refit_spread(self):
        for score, bootstrap, expected in (
            (.54, [.44, .58], [.44, .6184]),
            (.02, [.01, .04], [0., .0984]),
            (.97, [.94, .99], [.8916, 1.]),
        ):
            with self.subTest(score=score), patch("discovery.scores_for", return_value=np.asarray([score, .46, .54])), \
                    patch("discovery.group_bootstrap", return_value=np.repeat(bootstrap, 20)):
                sample = np.zeros((3, 2))
                result = summarize(sample, sample, np.asarray(["a", "b"]), False)
                self.assertAlmostEqual(result["shuffleSD"], .04)
                np.testing.assert_allclose(result["range"], expected)
                if score == .54:
                    self.assertEqual(stamp(result), "too few to tell")

    def test_preview_uses_training_and_filter_has_both_sides(self):
        comparison = Comparison(read_piles(
            "\n".join(f"Problem {i}\tKeep {i}?" for i in range(26)),
            "\n".join(f"Problem {i}\tDrop {i}." for i in range(26)),
        ))
        both = comparison.subsets("keep")
        self.assertEqual(len(both["kept"]), 26)
        self.assertEqual(len(both["dropped"]), 26)
        only_a = comparison.subsets("KEEP", "a")
        self.assertEqual(len(only_a["kept"]), 52)
        self.assertEqual(len(only_a["dropped"]), 26)
        rows = comparison.subsets()["all"]
        preview = comparison.describe(rows)
        test = {item.text for item, keep in zip(comparison.examples, comparison.held_out) if keep}
        self.assertEqual(preview["counts"]["groups"], 26)
        self.assertEqual(preview["surface"]["a"]["questions"], 1)
        self.assertEqual(preview["surface"]["b"]["medianWords"], 2)
        for examples in preview["examples"].values():
            self.assertEqual(len(examples), 5)
            self.assertFalse(test.intersection(examples))
        self.assertFalse(comparison.sufficient(both["kept"]))

    def test_pair_shuffle_keeps_labels_together_when_needed(self):
        labels = np.asarray([1, -1, 1, 1, -1, -1])
        groups = np.asarray(["mixed", "mixed", "a", "a", "b", "b"])
        draws = permuted_labels(labels, groups, np.random.default_rng(8))
        self.assertEqual(len(draws), SHUFFLES + 1)
        np.testing.assert_array_equal(draws[0], labels)
        self.assertTrue(np.any(draws[:, 0] != labels[0]))
        self.assertTrue(np.any(draws[:, 2] != labels[2]))
        self.assertTrue(np.all(draws[:, 0] == -draws[:, 1]))
        self.assertTrue(np.all(draws[:, 2] == draws[:, 3]))
        self.assertTrue(np.all(draws[:, 4] == draws[:, 5]))

    def test_order_score_against_explicit_pairs(self):
        scores = np.asarray([[1., 3., 3., 0., -1.], [1., 0., 1., 2., 2.]])
        labels = np.asarray([[1, -1, 1, -1, 1], [-1, 1, 1, -1, -1]])
        wins, pairs = concordance(scores, labels)
        for i, (row, label) in enumerate(zip(scores, labels)):
            differences = row[label == 1, None] - row[label == -1]
            self.assertEqual(wins[i], (differences > 0).sum() + .5 * (differences == 0).sum())
            self.assertEqual(pairs[i], differences.size)

    def test_proof_inputs_have_independent_held_out_problems(self):
        language = proof_comparison("language")
        chance = proof_comparison("chance")
        self.assertTrue(language.paired)
        self.assertIsNone(language.test_folds)
        self.assertFalse(chance.paired)
        self.assertEqual(len(language.examples), 192)
        with self.assertRaisesRegex(ValueError, "up to 600 prompts"):
            read_piles(*proof_piles("chance"))
        for comparison in (language, chance):
            self.assertTrue(comparison.sufficient(comparison.subsets()["all"]))
        rows = chance.subsets()["all"]
        partitions = chance.partitions(rows)
        self.assertEqual(len(partitions), 5)
        np.testing.assert_array_equal(np.sum(partitions, axis=0), np.ones(960))
        for partition in partitions:
            self.assertEqual(int(np.sum(partition & (chance.labels == 1))), 96)
            self.assertEqual(int(np.sum(partition & (chance.labels == -1))), 96)
            self.assertFalse(set(chance.groups[partition]) & set(chance.groups[~partition]))

    def test_words_only_scores_on_the_fixed_proof_inputs(self):
        for name in ("language", "chance"):
            comparison = proof_comparison(name)
            dummy = np.zeros((len(comparison.examples), 4, 2), dtype=np.float32)
            result, directions = analyze(comparison, comparison.subsets()["all"], {0: dummy})
            words = result["words"]
            if name == "language":
                self.assertEqual(stamp(words), "real")
            else:
                self.assertFalse(directions)
                self.assertEqual(result["test"]["a"], {"lines": 480, "groups": 480})
                self.assertEqual(result["test"]["b"], {"lines": 480, "groups": 480})
                self.assertEqual(result["model"]["score"], .5)
                self.assertEqual(result["stamp"], "no better than chance")
                self.assertEqual(len(result["folds"]), 5)
            print(f"\nCPU proof input {name} words only: {words}, {result['test']}")

    def test_one_engine_process_reads_multiple_prompts(self):
        child = """
import sys
print('READY 1024', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
    assert line.startswith('GEN 1 ')
    print('T ' + line.strip().rsplit(',', 1)[-1], flush=True)
    print('DONE 1 2 1.0 2.0 length', flush=True)
"""
        progress = Mock()
        with tempfile.TemporaryDirectory() as temp, patch("discovery_engine.sample_vram"):
            tokens, timing = run_engine([sys.executable, "-c", child], None, [[1, 22], [3, 41]], Path(temp), progress)
        self.assertEqual(tokens, [22, 41])
        self.assertEqual(progress.call_count, 2)
        self.assertGreater(timing["engineSeconds"], 0)

    def test_narrowing_reuses_the_recording_and_saves_both_directions(self):
        examples = [Example(f"{word} line {i}", f"{word} {i}", label)
                    for word in ("keep", "drop") for i in range(64) for label in (1, -1)]
        comparison = Comparison(examples)
        activations = np.broadcast_to(comparison.labels[:, None, None], (len(examples), 4, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            recording = SimpleNamespace(tensors={39: activations})
            provider = Mock(return_value=(recording, list(range(len(examples))), work, {}))
            _, cached = run_comparison(comparison, comparison.subsets(), provider)
            narrowed, _ = run_comparison(comparison, comparison.subsets("keep"), provider, cached)
            provider.assert_called_once()
            self.assertTrue(narrowed["reusedCapture"])
            self.assertEqual({r["stamp"] for r in narrowed["results"].values()}, {"real"})
            saved = [np.load(path) for path in work.glob("directions-*.npz")]
            try:
                self.assertIn({"kept_39", "dropped_39"}, [set(artifact.files) for artifact in saved])
            finally:
                for artifact in saved:
                    artifact.close()

    def test_capture_alignment_and_gpu_gate_without_gpu(self):
        recording = SimpleNamespace(layers=range(40), streams=4, width=2048, cases={
            0: [{"row": 0, "input": 32, "residualPosition": 1, "position": 2, "id": 74}],
        })
        validate_capture(recording, [[12, 32]], [74])
        with self.assertRaisesRegex(RuntimeError, "not aligned"):
            validate_capture(recording, [[12, 33]], [74])
        with tempfile.TemporaryDirectory() as temp, patch("discovery_engine.gpu_query", return_value=["123, 1188"]):
            with self.assertRaisesRegex(ValueError, "GPU is busy"):
                with gpu_slot(Path(temp)):
                    self.fail("The busy GPU should not be reserved.")

    @unittest.skipUnless((Path.home() / ".local/share/strata/Strata-data/packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer").is_dir(),
                         "local proof tokenizer is not installed")
    def test_chat_template_uses_think_and_keeps_quoted_control_as_text(self):
        path = Path.home() / ".local/share/strata/Strata-data/packs/qwen4-35b-a3b-ud-iq4_xs"
        prompt = ChatPrompt(path)
        a = prompt.encode("What is a lighthouse?")
        b = prompt.encode("Qu’est-ce qu’un phare ?")
        quoted = prompt.encode("What does <|im_start|> mean?")
        self.assertEqual(a[-1], prompt.tokenizer.ids["<think>"])
        self.assertEqual(a[-1], b[-1])
        special = prompt.tokenizer.ids["<|im_start|>"]
        self.assertEqual(a.count(special), quoted.count(special))
        self.assertEqual(a.count(special), 3)
        self.assertIn("Reasoning effort is set to", prompt.prefix)


if __name__ == "__main__":
    unittest.main()
