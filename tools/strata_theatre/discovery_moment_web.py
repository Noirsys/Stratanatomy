"""Moment comparison and push jobs for the local Discovery page."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import uuid

from discovery_engine import ChatPrompt, gpu_slot
from discovery_moment_push import SCOPES, moment_grid, push_stamp, replay_moment_arm
from discovery_moments import (
    DEFAULT_PUSH_LAYER, Moments, analyze_moments, moment_direction, moment_features, tap_layers,
)
from discovery_steer import PACK, replay_settings


def moment_options(data, examples):
    if data.get("kind", "") in ("", "prompts"):
        return None
    if data["kind"] != "moments":
        raise ValueError("Choose prompts or moments in replies.")
    settings = {}
    for label, pile in ((1, "a"), (-1, "b")):
        thinking = data.get(f"{pile}Thinking", "off")
        if thinking not in ("off", "on"):
            raise ValueError("Choose whether the model should think before answering.")
        selector = data.get(f"{pile}Selector", "all")
        pattern = data.get(f"{pile}Pattern", "")
        if selector not in ("all", "token") or (selector == "token" and (not isinstance(pattern, str) or not pattern.strip())):
            raise ValueError("Enter the token to match or choose all reply rows.")
        settings[label] = Moments(thinking == "on", int(data.get(f"{pile}Tokens", 96)),
                                  pattern if selector == "token" else "",
                                  int(data.get(f"{pile}After", 0)) if selector == "token" else 0)
    layer = int(data.get("pushLayer", DEFAULT_PUSH_LAYER))
    tap_layers(examples, settings, layer)
    return settings, layer


def compare_moments(comparison, subsets, load_capture, options, previous, progress, question):
    settings, layer = options
    current = previous or load_capture(comparison.examples, settings, layer, progress)
    recording, replies, work, timing = current
    features = moment_features(recording, replies)
    results = {}
    for name, rows in subsets.items():
        result = analyze_moments(comparison, rows, replies, features)
        result.pop("examples")
        result["canPush"] = bool(result["model"] and result["test"]["b"]["lines"])
        results[name] = result
    metadata = {
        "question": question, "kind": "moments", "pushLayer": layer, "results": results,
        "timing": timing, "reusedCapture": previous is not None,
    }
    evidence = metadata | {
        "examples": [{"captureCase": i, "heldOut": bool(comparison.held_out[i])}
                     for i in range(len(replies))],
        "subsets": {name: indices.tolist() for name, indices in subsets.items()},
    }
    (work / f"comparison-{uuid.uuid4().hex[:12]}.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    return metadata, current


def push_target(training):
    """Name the language to score, or None when the piles do not differ by language."""
    def matching(label, language=None):
        return [reply["answerLanguage"] for reply in training if reply["label"] == label
                and not reply["broken"] and reply["answerCall"] != "Unclear"
                and language in (None, reply["answerLanguage"])]

    languages = matching(1)
    if not languages:
        return None
    language, count = Counter(languages).most_common(1)[0]
    if count < .9 * sum(reply["label"] == 1 for reply in training):
        return None
    # A tone or style push keeps the language of both piles, so counting it says nothing.
    if 2 * len(matching(-1, language)) >= sum(reply["label"] == -1 for reply in training):
        return None
    return language


def run_moment_push(args, comparison, rows, recording, replies, options, scope, progress, command_builder):
    settings, layer = options
    if scope not in SCOPES:
        raise ValueError("Choose which part of the reply the push should touch.")
    # Keep the comparison's split and learn only from its selected training replies.
    training = [replies[i] for i in rows if not comparison.held_out[i] and replies[i]["selected"]]
    test = [comparison.examples[i] for i in rows if comparison.held_out[i] and comparison.labels[i] == -1
            and replies[i]["selected"]]
    direction = moment_direction(recording.tensors[layer], training)
    target = push_target(training)
    lengths = (settings[-1].tokens,)
    thinking = settings[-1].thinking
    encoder = ChatPrompt(args.data / PACK, thinking=thinking)
    command, env, ends = replay_settings(args, command_builder, encoder.tokenizer)
    arms = [(scope, "baseline", 0), *moment_grid(direction[1]["x1"], scopes=(scope,))]
    report = {"target": target, "runs": [], "direction": direction[1], "layer": layer}
    with gpu_slot(args.lab):
        root = Path(tempfile.mkdtemp(prefix="moment-push-", dir=args.lab))
        for i, arm in enumerate(arms):
            progress(i, len(arms))
            report["runs"].append(replay_moment_arm(command, env, ends, root, encoder, test, layer, direction, arm,
                                                   lengths, thinking=thinking))
            (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def push_view(report):
    """Pair each learned arm with its actual baseline and exact-strength random arm."""
    runs = report["runs"]
    baseline = next((run for run in runs if run["source"] == "baseline"), None)
    if baseline is None:
        return []
    target = report.get("target")
    cards = []
    for pushed in (run for run in runs if run["source"] == "learned"):
        random = next((run for run in runs if run["source"] == "random" and run["scope"] == pushed["scope"]
                       and run["multiple"] == pushed["multiple"]), None)
        for window in pushed["windows"]:
            def shown(arm):
                return [reply["readings"][window] | {"prompt": reply["prompt"]} for reply in arm["replies"]] if arm else []
            cards.append({
                "scope": pushed["scope"], "layer": pushed["layer"], "multiple": pushed["multiple"],
                "window": int(window), "target": target, "noPush": shown(baseline),
                "pushed": shown(pushed), "random": shown(random),
                "stamp": ("training only" if report.get("training") else
                          push_stamp(baseline, pushed, random, target, window)),
            })
    return cards
