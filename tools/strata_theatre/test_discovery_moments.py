import unittest
from unittest.mock import patch

import numpy as np

from discovery import Comparison, Example
from discovery_engine import ChatPrompt
from discovery_moment_proof import project_gpu_seconds, token_parity, training_gate
from discovery_moment_push import moment_grid
from discovery_moment_web import moment_options, push_target, push_view
from discovery_moments import Moments, analyze_moments, moment_direction, moment_features, selected_rows, tap_layers


def reply(group, label, rows):
    return {"group": group, "label": label, "selected": rows, "rows": rows}


class MomentTests(unittest.TestCase):
    def test_row_zero_excluded_and_pattern_with_following_rows(self):
        case = [{"row": row + 12, "id": token} for row, token in enumerate([1, 2, 1, 1, 2, 1])]
        decode = lambda ids: {1: " Wait", 2: "please"}[ids[0]]
        self.assertEqual(selected_rows(case, Moments(), decode), [13, 14, 15, 16, 17])
        self.assertEqual(selected_rows(case, Moments(pattern="Wait", after=1), decode), [14, 15, 16, 17])
        self.assertEqual(selected_rows(case[:2], Moments(pattern=" Wait"), decode), [])

    def test_empty_selection_is_too_few(self):
        comparison = Comparison([Example("first", "pair", 1), Example("second", "pair", -1)])
        case = [{"row": 0, "id": 1}, {"row": 1, "id": 2}]
        empty = selected_rows(case, Moments(pattern="Wait"), lambda _: "Continue")
        result = analyze_moments(comparison, np.arange(2), [reply("pair", 1, empty), reply("pair", -1, empty)], {})
        self.assertEqual(result["stamp"], "too few to tell")
        self.assertEqual(result["counts"]["lines"], 0)

    def test_paired_difference_balances_problems_and_averages_streams(self):
        raw = np.array([[[0, 0], [2, 2]], [[1, 4], [3, 4]], [[5, 2], [7, 2]],
                        [[7, 0], [9, 0]], [[3, 0], [5, 0]]], dtype=np.float16)
        replies = [reply("p2", -1, [4]), reply("p1", 1, [1, 2]), reply("p2", 1, [3]), reply("p1", -1, [0])]
        vector, info = moment_direction(raw, replies)
        # p1 difference = [3, 2]; p2 difference = [4, 0].
        np.testing.assert_allclose(vector * info["trainingGapRMS"], [3.5, 1])
        self.assertEqual(info["pairs"], 2)
        self.assertEqual(set(info["perProblemCosine"]), {"p1", "p2"})
        self.assertAlmostEqual(info["splitHalfCosine"], 3 / np.sqrt(13), places=6)

    def test_unpaired_each_reply_counts_once(self):
        raw = np.array([[1, 2], [1, 2], [7, 6], [2, 3]], dtype=np.float16)[:, None, :]
        replies = [reply("aa", 1, [0, 1]), reply("ab", 1, [2]), reply("ba", -1, [3])]
        vector, info = moment_direction(raw, replies)
        np.testing.assert_allclose(vector * info["trainingGapRMS"], [2, 1], rtol=1e-6)
        self.assertEqual(info["pairs"], 0)

    def test_one_ridge_example_per_reply(self):
        class Recording:
            streams, width = 1, 2
            tensors = {16: np.array([[[1, 2]], [[3, 6]], [[9, 12]]])}

        features = moment_features(Recording(), [reply("a", 1, [0, 1]), reply("b", -1, [2])])
        np.testing.assert_array_equal(features[16], [[[2, 4]], [[9, 12]]])

    def test_capture_uses_each_piles_thinking_setting_and_length(self):
        from discovery_moments import capture_moments
        from pathlib import Path
        from tempfile import TemporaryDirectory

        examples = [Example("a", "p", 1), Example("b", "p", -1)]
        outputs = [{"tokens": [4, 5], "finish": "length"}, {"tokens": [6, 7], "finish": "length"}]

        class Trace:
            layers, streams, width = [16], 4, 2048
            cases = {
                0: [{"row": 0, "id": 4, "input": 1}, {"row": 1, "id": 5}],
                1: [{"row": 2, "id": 6, "input": 2}, {"row": 3, "id": 7}],
            }

        with TemporaryDirectory() as temp, patch("discovery_moments.ChatPrompt") as enc, \
                patch("discovery_moments.replay_settings", return_value=([], {}, set())), \
                patch("discovery_moments.run_requests", return_value=(outputs, {})) as run, \
                patch("discovery_moments.reply_readings") as readings:
            work = Path(temp)
            (work / "tap/run-0").mkdir(parents=True)
            readings.side_effect = lambda _, ids, **kw: {"thinking": kw["thinking"]}
            enc.decode.side_effect = lambda ids: " ".join(map(str, ids))
            enc.side_effect = lambda _, thinking: type("Encoder", (), {
                "encode": lambda self, text, count: [1 if thinking else 2], "tokenizer": enc,
            })()
            args = type("Args", (), {"data": work})()
            _, replies, _ = capture_moments(args, examples, {1: Moments(True, 16), -1: Moments()},
                                             (16,), work, lambda *_: None,
                                             recording_class=lambda *_a, **_kw: Trace(), command_builder=None)
        self.assertEqual(run.call_args.args[2], [([1], 16), ([2], 96)])
        self.assertEqual([(r["thinking"], r["selected"]) for r in replies], [(True, [1]), (False, [3])])

    def test_context_cap_includes_template(self):
        encoder = ChatPrompt.__new__(ChatPrompt)
        encoder.prefix, encoder.suffix, encoder.final_marker = "", "", "<think>"
        encoder.tokenizer = type("Tokenizer", (), {
            "ids": {"<think>": 1}, "encode": lambda *_a, **_kw: [1] * 25,
        })()
        self.assertEqual(len(encoder.encode("prompt", 999)), 25)
        with self.assertRaisesRegex(ValueError, "25 tokens"):
            encoder.encode("prompt", 1000)

    def test_layer_budget_keeps_chosen_layer(self):
        examples = [Example("test", str(i), 1) for i in range(500)]
        self.assertEqual(tap_layers(examples, {1: Moments(tokens=96)}, 33), (4, 33))
        with self.assertRaisesRegex(ValueError, "2 GB"):
            tap_layers(examples, {1: Moments(tokens=512)}, 16)

    def test_strength_grid_controls_and_threshold(self):
        for x1, strengths, controls in ((.45, {1, 2, 4}, {2, 4}), (.46, {.5, 1, 2}, {1, 2})):
            grid = moment_grid(x1)
            for scope in ("all-positions", "reply-only"):
                self.assertEqual({m for s, source, m in grid if s == scope and source == "learned"}, strengths)
                self.assertEqual({m for s, source, m in grid if s == scope and source == "random"}, controls)

    def test_training_gate_checks_both_windows(self):
        runs = [
            {"scope": "reply-only", "source": "learned", "multiple": 2,
             "windows": {"96": {"calls": {"French": 2}}, "160": {"calls": {"French": 8}}}},
            {"scope": "reply-only", "source": "random", "multiple": 2,
             "windows": {"96": {"calls": {"English": 8}}, "160": {"calls": {"English": 8}}}},
        ]
        with self.assertRaisesRegex(RuntimeError, "training x2"):
            training_gate(runs)
        runs[0]["windows"]["96"]["calls"]["French"] = 3
        training_gate(runs)

    def test_parity_reports_one_based_position_and_token_ids(self):
        report = token_parity([{"group": "p", "tokens": [42, 7]}], [{"group": "p", "tokens": [42, 6]}])
        self.assertEqual(report, {"identical": 0, "total": 1,
                                  "firstDifference": {"group": "p", "token": 2, "actual": 7, "reference": 6}})

    def test_web_moments_settings_are_per_pile(self):
        examples = [Example("a", "p", 1), Example("b", "p", -1)]
        data = {"kind": "moments", "bThinking": "on", "bTokens": "512", "bSelector": "token",
                "bPattern": "Wait", "bAfter": "3", "pushLayer": "8"}
        settings, layer = moment_options(data, examples)
        self.assertEqual(settings, {1: Moments(), -1: Moments(True, 512, "Wait", 3)})
        self.assertEqual(layer, 8)
        self.assertIsNone(moment_options({"kind": "prompts"}, examples))

    def test_push_target_needs_a_language_difference(self):
        def replies(label, *languages):
            return [{"label": label, "answerLanguage": name, "answerCall": name, "broken": []} for name in languages]

        english = replies(-1, *["English"] * 10)
        self.assertEqual(push_target(replies(1, *["French"] * 10) + english), "French")
        self.assertIsNone(push_target(replies(1, *["English"] * 10) + english))
        self.assertIsNone(push_target(replies(1, *["French"] * 8, "English", "English") + english))
        self.assertIsNone(push_target(english))

    def test_three_way_view_uses_exact_strength_scope_and_read_window(self):
        def arm(source, multiple, french, scope="all-positions"):
            replies = []
            for i in range(48):
                lang = "French" if i < french else "English"
                reading = {"answerLanguage": lang, "answerCall": lang, "broken": []}
                replies.append({"group": str(i), "prompt": "prompt", "readings": {"96": reading}})
            return {"scope": scope, "layer": 16, "source": source, "multiple": multiple,
                    "windows": {"96": {}}, "replies": replies}

        runs = [arm("baseline", 0, 0), arm("learned", 1, 47), arm("learned", 2, 47),
                arm("random", 2, 0), arm("random", 1, 1, "reply-only")]
        low, middle = push_view({"target": "French", "runs": runs})
        self.assertEqual((low["stamp"], low["random"]), ("too few to tell", []))
        self.assertEqual(middle["stamp"], "real")
        self.assertEqual([middle[key][0]["answerCall"] for key in ("noPush", "pushed", "random")],
                         ["English", "French", "English"])

    def test_moment_ridge_holds_entire_problems_out(self):
        examples, replies, tensors = [], [], []
        for group in range(32):
            for label in (1, -1):
                examples.append(Example("prompt", str(group), label))
                replies.append(reply(str(group), label, [len(tensors)]))
                replies[-1]["selectedText"] = "same words"
                tensors.append([[float(label), group * .1]])
        comparison = Comparison(examples)
        for group in range(32):
            self.assertEqual(comparison.held_out[2 * group], comparison.held_out[2 * group + 1])
        result = analyze_moments(comparison, np.arange(64), replies, {16: np.asarray(tensors)})
        self.assertEqual(result["stamp"], "real")
        self.assertEqual(result["test"]["groups"], 16)
        self.assertEqual(result["model"]["score"], 1.0)
        self.assertEqual(result["words"]["score"], .5)

    def test_gpu_projection_accounts_for_measured_slowdown(self):
        def arm(source, multiple, seconds):
            return {"source": source, "multiple": multiple, "timing": {"engineSeconds": seconds}}

        archived = [arm("baseline", 0, 150), arm("learned", 2, 150), arm("random", 2, 150),
                    *[arm(source, multiple, 150) for source in ("learned", "random") for multiple in (1, 4)]]
        measured = [arm("baseline", 0, 180), arm("learned", 2, 180), arm("random", 2, 180)]
        self.assertEqual(project_gpu_seconds(1140, measured, archived), 1860)
