"""Read and compare moments in unpushed model replies."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile

import numpy as np

from discovery import Comparison, analyze, group_rows, stable_order
from discovery_engine import ChatPrompt, CONTEXT, LAYERS, run_requests
from discovery_steer import PACK, replay_settings, reply_readings, rms

DEFAULT_PUSH_LAYER = 16
MOMENT_LAYERS = (4, 20, 34, 8, 28, 39, 12, 16)
ROW_BYTES = 4 * 2048 * 2
TAP_BUDGET = 2_000_000_000


@dataclass(frozen=True)
class Moments:
    thinking: bool = False
    tokens: int = 96
    pattern: str = ""
    after: int = 0

    def __post_init__(self):
        if not isinstance(self.thinking, bool) or type(self.tokens) is not int or not 1 <= self.tokens < CONTEXT:
            raise ValueError(f"Enter a reply length from 1 to {CONTEXT - 1} tokens.")
        if not isinstance(self.pattern, str) or type(self.after) is not int or not 0 <= self.after < self.tokens:
            raise ValueError("Choose how many tokens after the match to include, within the reply length.")


def selected_rows(case, moments, decode):
    # Each tap row carries the ID it predicts. The first such row processed
    # the final prompt token, so it is excluded even when its ID matches.
    reply = case[1:]
    pattern = moments.pattern.strip()
    if not pattern:
        return [entry["row"] for entry in reply]
    positions = set()
    for i, entry in enumerate(reply):
        if decode([entry["id"]]).strip() == pattern:
            positions.update(range(i, min(len(reply), i + moments.after + 1)))
    return [reply[i]["row"] for i in sorted(positions)]


def tap_layers(examples, settings, push_layer):
    if type(push_layer) is not int or push_layer not in LAYERS:
        raise ValueError("Choose a layer from 0 through 39.")
    # Leave room for the JSONL index and reply metadata alongside float16 rows.
    tokens = sum(settings[example.label].tokens for example in examples)
    slots = TAP_BUDGET // (tokens * (ROW_BYTES + 1024))
    if not slots:
        raise ValueError("Use fewer prompts or a shorter reply length to fit the 2 GB recording limit.")
    priority = [push_layer] + [layer for layer in MOMENT_LAYERS if layer != push_layer]
    return tuple(sorted(priority[:slots]))


def capture_moments(args, examples, settings, layers, work, progress, *, recording_class, command_builder):
    """Capture one uninterrupted unpushed generation per prompt. Caller owns the GPU slot."""
    encoders = {mode: ChatPrompt(args.data / PACK, thinking=mode)
                for mode in {item.thinking for item in settings.values()}}
    requests = [(encoders[item.thinking].encode(example.text, item.tokens), item.tokens)
                for example in examples for item in (settings[example.label],)]
    command, env, ends = replay_settings(args, command_builder, next(iter(encoders.values())).tokenizer)
    env.update(STRATA_TAP=str(work / "tap"), STRATA_TAP_LAYERS=",".join(map(str, layers)))
    outputs, timing = run_requests(command, env, requests, work, progress, guard_gpu=True)
    traces = list((work / "tap").glob("run-*"))
    if len(traces) != 1:
        raise RuntimeError("Expected one reply recording.")
    recording = recording_class(traces[0], measure=False)
    if (tuple(recording.layers) != tuple(layers) or (recording.streams, recording.width) != (4, 2048)
            or set(recording.cases) != set(range(len(examples)))):
        raise RuntimeError("The recording does not match the requested layers or prompts.")
    replies = []
    for i, (example, (ids, _), output) in enumerate(zip(examples, requests, outputs)):
        tokens = output["tokens"]
        case = recording.cases[i]
        if not case or [entry["id"] for entry in case] != tokens or case[0]["input"] != ids[-1]:
            raise RuntimeError(f"The recorded rows and emitted tokens differ for prompt {i + 1}.")
        item = settings[example.label]
        tokenizer = encoders[item.thinking].tokenizer
        reading = reply_readings(tokenizer, tokens, thinking=item.thinking, finish=output["finish"],
                                 ends=ends, read_tokens=item.tokens)
        selected = selected_rows(case, item, tokenizer.decode)
        by_row = {entry["row"]: entry["id"] for entry in case[1:]}
        replies.append(output | {
            "group": example.group, "prompt": example.text, "label": example.label,
            "promptTokens": len(ids), "selected": selected,
            "selectedText": tokenizer.decode([by_row[row] for row in selected]),
            "rows": [entry["row"] for entry in case[1:]], "generated": len(tokens),
        } | reading)
    (work / "capture.json").write_text(json.dumps({"replies": replies, "timing": timing}, ensure_ascii=False))
    return recording, replies, timing


def new_moment_capture(args, examples, settings, layer, progress, *, recording_class, command_builder):
    from discovery_engine import gpu_slot

    if not args.engine:
        raise ValueError("Start Discovery with its lab engine to read replies.")
    layers = tap_layers(examples, settings, layer)
    with gpu_slot(args.lab):
        work = Path(tempfile.mkdtemp(prefix="moments-", dir=args.lab))
        recording, replies, timing = capture_moments(args, examples, settings, layers, work, progress,
                                                    recording_class=recording_class, command_builder=command_builder)
    return recording, replies, work, timing


def moment_features(recording, replies):
    return {layer: np.stack([
        raw[reply["selected"]].astype(np.float32).mean(axis=0) if reply["selected"] else
        np.zeros((recording.streams, recording.width), dtype=np.float32) for reply in replies
    ]) for layer, raw in recording.tensors.items()}


def analyze_moments(comparison, rows, replies, features):
    selected = np.asarray([i for i in rows if replies[i]["selected"]], dtype=int)
    words = [replace(example, text=reply.get("selectedText", ""))
             for example, reply in zip(comparison.examples, replies)]
    reply_comparison = Comparison(words, cross_validated=comparison.test_folds is not None)
    result, _ = analyze(reply_comparison, selected, features)
    result["recordedLayers"] = list(features)
    result["selectedRows"] = sum(len(replies[i]["selected"]) for i in selected)
    return result


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 and np.isfinite(norm) else None


def moment_direction(raw, replies):
    """Pair by problem when possible, otherwise give each reply equal weight."""
    replies = [reply for reply in replies if reply["selected"]]
    groups = np.asarray([reply["group"] for reply in replies])
    labels = np.asarray([reply["label"] for reply in replies])
    shared = set(groups[labels == 1]) & set(groups[labels == -1])
    if shared:
        keep = np.isin(groups, list(shared))
        replies = [reply for reply, used in zip(replies, keep) if used]
        groups, labels = groups[keep], labels[keep]
    if not np.any(labels == 1) or not np.any(labels == -1):
        raise ValueError("Both piles need some matching reply moments to measure a push.")
    means = np.stack([raw[reply["selected"]].astype(np.float32).mean(axis=(0, 1)) for reply in replies])

    def difference(indices):
        a, b = indices[labels[indices] == 1], indices[labels[indices] == -1]
        if len(a) and len(b):
            return means[a].mean(axis=0) - means[b].mean(axis=0)
        return None

    all_indices = np.arange(len(replies))
    by_problem = group_rows(groups)
    if shared:
        contrasts = np.stack([difference(indices) for indices in by_problem])
        direction = contrasts.mean(axis=0)
    else:
        direction = difference(all_indices)
        pile_a, pile_b = means[labels == 1].mean(axis=0), means[labels == -1].mean(axis=0)
        contrasts = np.stack([
            means[indices].mean(axis=0) - pile_b if labels[indices[0]] == 1 else pile_a - means[indices].mean(axis=0)
            for indices in by_problem
        ])
    halves = np.isin(groups, stable_order(groups, "steering-halves")[::2])
    if shared:
        left_half = np.asarray([halves[indices[0]] for indices in by_problem])
        left = contrasts[left_half].mean(axis=0) if left_half.any() else None
        right = contrasts[~left_half].mean(axis=0) if (~left_half).any() else None
    else:
        left, right = difference(all_indices[halves]), difference(all_indices[~halves])
    gap = float(rms(direction))
    typical = float(np.median(np.concatenate([
        rms(raw[reply["rows"]].astype(np.float32), axis=2).ravel() for reply in replies
    ])))
    if not np.isfinite([gap, typical]).all() or min(gap, typical) <= 0:
        raise ValueError("The selected moments do not have a usable push direction.")
    return direction / gap, {
        "trainingGapRMS": gap, "replyStreamRMS": typical, "x1": gap / typical, "pairs": len(shared),
        "splitHalfCosine": cosine(left, right) if left is not None and right is not None else None,
        "perProblemCosine": {str(groups[indices[0]]): cosine(contrast, direction)
                             for indices, contrast in zip(by_problem, contrasts)},
    }
