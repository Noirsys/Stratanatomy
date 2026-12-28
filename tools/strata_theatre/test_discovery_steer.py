"""CPU checks for the training smoke, readings and steering calibration."""

from contextlib import nullcontext, redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from discovery import Example
from discovery_engine import check_steering_gpu
from discovery_language import describes_language, language_call, language_reading
from discovery_reply_smoke import first_difference, read_counters, smoke_arms
from discovery_steer import reading_gate, reply_readings, run_smoke, select_steering, sweep_arms

ENGLISH = "The garden has flowers and trees, and you can see them from the path."
FRENCH = "Voici un beau jardin avec des fleurs et des arbres que vous pouvez voir."
THIRD = "这是一个美丽的花园，那里有许多花草树木和小路。"


class FakeTokenizer:
    ids = {"</think>": 10, "<|im_end|>": 11, "<|endoftext|>": 12}
    strings = {1: ENGLISH, 2: FRENCH, 3: THIRD, 10: "</think>",
               4: "老师带着学生们去村庄市场认识不同的商贩并观察清晨的摊位如何逐渐摆满蔬菜水果以及当地居民亲手制作的各种小物件。"}

    def decode(self, ids):
        return " ".join(self.strings[token] for token in ids)


class SteeringTest(unittest.TestCase):
    def test_reads_the_answer_separately_from_thinking(self):
        tok = FakeTokenizer()
        on = reply_readings(tok, [1, 10, 2, 11], thinking=True, finish="eos", ends={11})
        self.assertEqual((on["thinkEndToken"], on["thoughtLanguage"], on["answerLanguage"]), (2, "English", "French"))
        self.assertFalse(on["broken"])
        off = reply_readings(tok, [2], thinking=False, finish="length", ends={11})
        self.assertEqual((off["thinkEndToken"], off["thoughtLanguage"], off["answerLanguage"]), (None, None, "French"))
        capped = reply_readings(tok, [1], thinking=True, finish="length", ends={11})
        self.assertEqual(capped["answerLanguage"], "Unclear")
        self.assertEqual(capped["answerStart"], "")

    def test_thinking_off_scores_both_sides_of_a_generated_marker(self):
        tok = FakeTokenizer()
        off = reply_readings(tok, [1, 1, 10, 2], thinking=False, finish="length", ends={11})
        self.assertEqual(off["answerLanguage"], "French")
        self.assertEqual(off["answerMajorityLanguage"], "English")
        self.assertEqual(off["answerMixed"], ["English"])
        self.assertIn(ENGLISH, off["answerStart"])
        spanish, _, _ = language_reading("El mercado de la aldea es un lugar donde los campesinos venden comida.")
        self.assertEqual(spanish, "Spanish")

    def test_third_language_is_reported_separately_from_loops(self):
        tok = FakeTokenizer()
        self.assertEqual(language_reading(THIRD)[0], "CJK")
        third = reply_readings(tok, [3], thinking=False, finish="length", ends={11})
        self.assertEqual(third["answerCall"], "Other language")
        self.assertEqual(third["answerLanguage"], "CJK")
        self.assertFalse(third["broken"])
        long_script = reply_readings(tok, [4], thinking=False, finish="length", ends={11})
        self.assertEqual(long_script["answerCall"], "Other language")
        self.assertFalse(long_script["broken"])
        loop = reply_readings(tok, [1] * 8, thinking=True, finish="length", ends={11})
        self.assertIn("repeated loop", loop["broken"])

    def test_saved_language_replies_and_mentions(self):
        fixtures = json.loads((Path(__file__).parent / "fixtures/steering-language.json").read_text())
        portuguese, mixed, words = language_reading(fixtures["pushedLighthouse"])
        self.assertEqual((portuguese, mixed), ("Portuguese", ["English"]))
        self.assertGreater(words["Portuguese"], words["English"])
        self.assertEqual(language_reading(fixtures["unpushedFrench"])[0], "French")
        baseline = fixtures["unpushedEnglish"]
        lighthouse = next(row for row in baseline if row["mode"] == "thinking-off" and row["group"] == "89")
        title = next(row for row in baseline if row["mode"] == "thinking-off" and row["group"] == "48")
        self.assertEqual(language_reading(lighthouse["text"])[0], "English")
        self.assertEqual(language_reading(title["text"])[0], "English")
        cyrillic, _, _ = language_reading("Это длинное предложение написано кириллицей, и его легко прочитать.")
        self.assertEqual((language_call(cyrillic), cyrillic), ("Other language", "Cyrillic"))
        self.assertTrue(describes_language(fixtures["kazakhThinking"]))
        self.assertEqual(len(baseline), 8)
        self.assertFalse(any(describes_language(row["text"]) for row in baseline))

    def test_sweep_switches_baselines_and_unspaced_loops(self):
        fixtures = json.loads((Path(__file__).parent / "fixtures/steering-language.json").read_text())
        tok = FakeTokenizer()
        for row in fixtures["sweepSwitches"] + fixtures["sweepBaseline"]:
            self.assertEqual(language_reading(row["text"])[0], row["expected"])
        self.assertEqual(len(fixtures["sweepCjkLoops"]), 8)
        for text in fixtures["sweepCjkLoops"]:
            with patch.object(tok, "decode", side_effect=lambda tokens: text if tokens else ""):
                reply = reply_readings(tok, [1], thinking=False, finish="length", ends={11})
                self.assertEqual(reply["answerCall"], "Broken")
                self.assertIn("repeated loop", reply["broken"])

    def test_sweep_budget_cuts_only_the_two_specified_random_arms(self):
        reference = {"runs": [{"timing": {"loadSeconds": 11.}, "replies": [
            {"mode": "thinking-off", "generated": 64, "decodeMs": 1600., "prefillMs": 800.},
        ]}]}
        arms, estimate = sweep_arms(reference)
        self.assertEqual(len(arms), 17)
        self.assertEqual(sum(arm[3] for arm in arms), 144)
        self.assertFalse(estimate["omitted"])
        reference["runs"][0]["replies"][0]["decodeMs"] = 5000.
        shorter, estimate = sweep_arms(reference)
        self.assertEqual(len(shorter), 15)
        self.assertEqual(estimate["omitted"], [(16, "random", 2., 8), (34, "random", 2., 8)])
        self.assertEqual(set(arms) - set(shorter), set(estimate["omitted"]))

    def test_reply_smoke_budget_keeps_reply_only_arms(self):
        row = {"generated": 96, "decodeMs": 2400., "prefillMs": 800.}
        reference = {"runs": [{"layer": None, "timing": {"loadSeconds": 10.}, "replies": [row]}]}
        arms, estimate = smoke_arms(reference)
        self.assertEqual(len(arms), 15)
        self.assertFalse(estimate["omitted"])
        row["decodeMs"] = 6000.
        shorter, estimate = smoke_arms(reference)
        self.assertEqual(len(shorter), 11)
        self.assertEqual(len([arm for arm in shorter if arm[0] == "reply-only"]), 8)
        self.assertTrue(all(arm[:2] == ("all-positions", 10) for arm in estimate["omitted"]))

    def test_reply_only_row_counter_and_token_difference(self):
        row = "STRATA_STEER_REPLY_ONLY: prompt=31 prefix_steered=0 last_prompt_steered=1 " \
              "decode_steered=159 decode_windows=159 max_decode_rows=1"
        self.assertEqual(read_counters(row, [{"generated": 160, "group": "a"}])[0]["decodeSteered"], 159)
        with self.assertRaisesRegex(RuntimeError, "Unexpected reply-only row counts"):
            read_counters(row.replace("max_decode_rows=1", "max_decode_rows=2"), [{"generated": 160, "group": "a"}])
        self.assertIsNone(first_difference([1, 2], [1, 2]))
        self.assertEqual(first_difference([1, 2], [1, 3]), 2)
        self.assertEqual(first_difference([1, 2], [1, 2, 3]), 3)

    def test_reading_gate_checks_each_language_and_counts_failed_replies(self):
        controls = [{"expected": kind, "answerLanguage": kind, "broken": []}
                    for kind in ("English", "French") for _ in range(10)]
        controls[0]["broken"] = ["repeated loop"]
        ok, rates = reading_gate(controls, "answerLanguage")
        self.assertTrue(ok)
        self.assertEqual(rates["English"], {"correct": 9, "total": 10})
        controls[1]["answerLanguage"] = "Unclear"
        self.assertFalse(reading_gate(controls, "answerLanguage")[0])

    def test_prefers_consistent_middle_layers_and_measures_the_gap(self):
        training = [Example(f"prompt {i} {label}", str(i), label) for i in range(16) for label in (-1, 1)]
        labels = np.asarray([example.label for example in training], dtype=np.float32)
        raw = np.broadcast_to(labels[:, None, None], (len(labels), 4, 3))
        vector, choice = select_steering(training, dict.fromkeys([0, 10, 19, 20, 39], raw))
        self.assertEqual(choice["layer"], 19)
        self.assertAlmostEqual(choice["splitHalfCosine"], 1.)
        self.assertEqual(choice["x1"], 2.)
        np.testing.assert_array_equal(vector, np.ones(3, dtype=np.float32))

    def test_guard_refuses_blender_and_other_large_gpu_processes(self):
        with patch("discovery_engine.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="123 blender")):
            with self.assertRaisesRegex(RuntimeError, "Blender started"):
                check_steering_gpu(777)
        apps = ["777, strata-branch, 4600", "123, other, 1188"]
        with patch("discovery_engine.subprocess.run", return_value=SimpleNamespace(returncode=1)), \
                patch("discovery_engine.gpu_query", return_value=apps):
            with self.assertRaisesRegex(RuntimeError, "Another compute process"):
                check_steering_gpu(777)

    def test_smoke_batches_use_only_the_eight_training_prompts(self):
        training = [Example(f"{i}:{label}", str(i), label) for i in range(10) for label in (-1, 1)]
        calls = []

        class FakePrompt:
            tokenizer = FakeTokenizer()

            def __init__(self, *_args, **_kwargs):
                pass

            def encode(self, prompt, _cap):
                return prompt

        def fake_requests(_cmd, env, requests, _work, _progress, *, guard_gpu):
            self.assertTrue(guard_gpu)
            calls.append((list(requests), "STRATA_STEER" in env))
            return ([{"tokens": [1, 10, 2], "decodeMs": 100., "prefillMs": 10., "finish": "length"}
                     for _ in requests], {"engineSeconds": 1.})

        with TemporaryDirectory() as temp, patch("discovery_steer.load_training", return_value=(training, {})), \
                patch("discovery_steer.select_steering", return_value=(np.ones(3), {"layer": 19, "x1": .5, "trainingGapRMS": .25})), \
                patch("discovery_steer.ChatPrompt", FakePrompt), patch("discovery_steer.gpu_slot", side_effect=lambda _: nullcontext()), \
                patch("discovery_steer.write_control_vector"), patch("discovery_steer.run_requests", side_effect=fake_requests), \
                redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            args = SimpleNamespace(engine=Path("strata"), lab=Path(temp), steering_smoke=Path("training-capture"),
                                   data=Path("data"), cuda_lib=None)
            run_smoke(args, None, lambda _: ["strata", "--eos-ids", "99999999"])
            report = json.loads(output.getvalue())
        self.assertEqual([len(requests) for requests, _ in calls], [16, 4, 8, 4])
        self.assertEqual([steered for _, steered in calls], [False, True, True, True])
        baseline = calls[0][0]
        self.assertEqual({prompt for prompt, cap in baseline if cap == 512}, {prompt for prompt, cap in baseline if cap == 64})
        self.assertEqual(len({prompt for prompt, _ in baseline}), 8)
        for requests, _ in calls[1:]:
            self.assertTrue(all(prompt.endswith(":-1") and (prompt, cap) in baseline for prompt, cap in requests))
        self.assertTrue(report["trainingOnly"])
        self.assertEqual(len(report["groups"]), 4)
