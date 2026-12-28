"""Training-only steering smoke and mechanical language readings for Discovery."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

from discovery import SEED, permuted_labels, selected_model_predictions, stable_order
from discovery_engine import ChatPrompt, gpu_slot, run_requests
from discovery_language import describes_language, language_call, language_reading, unspaced_loop
from discovery_proof import proof_comparison

STRENGTHS = (.5, 1., 2.)
READ_TOKENS = 96
SWEEP_LAYERS = (10, 16, 22, 28, 34)
PACK = "packs/qwen4-35b-a3b-ud-iq4_xs"


def repeated_tail(tokens):
    for size in range(1, 17):
        repeats = 8 if size == 1 else 4
        tail = tokens[-size:]
        if len(tokens) >= size * repeats and tokens[-size * repeats:] == tail * repeats:
            return True
    return False


def reply_readings(tokenizer, tokens, *, thinking, finish, ends, read_tokens=READ_TOKENS):
    ids = list(tokens)
    if ids and ids[-1] in ends:
        ids.pop()
    marker = tokenizer.ids["</think>"]
    close = ids.index(marker) + 1 if marker in ids else None
    thought = ids[:close - 1] if close else ids
    answer = (ids[close:] if close else []) if thinking else ids
    text = tokenizer.decode(ids)
    answer_start = tokenizer.decode(answer[:read_tokens]).strip()
    thought_start = tokenizer.decode(thought[:read_tokens]).strip() if thinking else ""
    answer_language, answer_mixed, answer_words = language_reading(answer_start)
    thought_language, thought_mixed, _ = language_reading(thought_start)
    majority = next(iter(answer_words), "Unclear")
    broken = []
    if repeated_tail(ids) or (thinking and repeated_tail(thought)) or unspaced_loop(answer_start):
        broken.append("repeated loop")
    if finish == "nonfinite" or text[:-1].count("\ufffd") >= 3 or re.search(r"[A-Za-z]{40,}", answer_start):
        broken.append("garbled output")
    return {"thinkEndToken": close, "thoughtLanguage": thought_language if thinking else None,
            "answerLanguage": answer_language, "answerStart": answer_start, "thoughtStart": thought_start,
            "answerCall": "Broken" if broken else language_call(answer_language), "answerMixed": answer_mixed,
            "answerMajorityLanguage": majority, "answerMajorityCall": language_call(majority),
            "answerLanguageWords": answer_words, "thoughtMixed": thought_mixed,
            "mentions_language": describes_language(text), "broken": broken, "text": text}


def reading_gate(unpushed, field):
    """Before a push can count, both languages must be recognizable unpushed."""
    rates = {}
    for expected in ("French", "English"):
        replies = [reply for reply in unpushed if reply["expected"] == expected]
        correct = sum(reply[field] == expected and not reply["broken"] for reply in replies)
        rates[expected] = {"correct": correct, "total": len(replies)}
    return all(values["total"] and values["correct"] / values["total"] >= .9 for values in rates.values()), rates


def smoke_readings(baseline):
    readings = {}
    for mode, field in (("thinking-on", "thoughtLanguage"), ("thinking-on", "answerLanguage"),
                        ("thinking-off", "answerLanguage")):
        passed, rates = reading_gate([row for row in baseline if row["mode"] == mode], field)
        readings[f"{mode}:{field}"] = {"meets90Percent": passed, "counts": rates}
    return readings


def load_training(capture, recording_class):
    comparison = proof_comparison("language")
    saved = json.loads((capture / "capture.json").read_text(encoding="utf-8"))
    by_text = {row["prompt"]: i for i, row in enumerate(saved["prompts"])}
    training = [example for example, held_out in zip(comparison.examples, comparison.held_out) if not held_out]
    order = [by_text[example.text] for example in training]
    recording = recording_class(capture / "tap/run-0", measure=False)
    layers = {layer: rows[order].astype(np.float32) for layer, rows in recording.tensors.items()}
    return training, layers


def rms(value, axis=None):
    return np.sqrt(np.mean(value * value, axis=axis))


def calibrate_layers(training, layers):
    labels = np.asarray([example.label for example in training])
    groups = np.asarray([example.group for example in training])
    split = np.isin(groups, stable_order(groups, "steering-halves")[::2])

    def difference(raw, subset):
        return raw[subset & (labels == 1)].mean(axis=(0, 1)) - raw[subset & (labels == -1)].mean(axis=(0, 1))

    choices = {}
    for layer, raw in layers.items():
        left, right = difference(raw, split), difference(raw, ~split)
        norm = np.linalg.norm(left) * np.linalg.norm(right)
        direction = difference(raw, np.ones(len(labels), bool))
        gap = float(rms(direction))
        typical = float(np.median(rms(raw, axis=2)))
        if np.isfinite([gap, typical, norm]).all() and min(gap, typical, norm) > 0:
            choices[layer] = direction / gap, {
                "layer": layer, "splitHalfCosine": float(left @ right / norm),
                "trainingGapRMS": gap, "typicalStreamRMS": typical, "x1": gap / typical,
            }
    return choices


def select_steering(training, layers):
    labels = np.asarray([example.label for example in training])
    groups = np.asarray([example.group for example in training])
    draws = permuted_labels(labels, groups, np.random.default_rng(SEED))
    cv = {}
    _, best = selected_model_predictions(layers, np.arange(len(training)), np.asarray([], dtype=int),
                                         draws, groups, True, layer_cv=cv)
    score, shuffle_sd = cv[best]
    near = [layer for layer, (quality, _) in cv.items() if quality >= score - 1.96 * shuffle_sd]
    candidates = [layer for layer in near if 10 <= layer <= 29] or near
    choices = calibrate_layers(training, {layer: layers[layer] for layer in candidates})
    if not choices:
        raise ValueError("The near-top layers do not have a usable steering direction.")
    layer = max(choices, key=lambda item: (choices[item][1]["splitHalfCosine"], -abs(item - 19.5), -item))
    vector, choice = choices[layer]
    return vector, choice | {"nearTopLayers": near}


def write_control_vector(path, layer, direction, amplitude):
    from gguf import GGUFWriter

    writer = GGUFWriter(path, "controlvector")
    try:
        writer.add_string("controlvector.model_hint", "qwen4exp")
        writer.add_float32(f"controlvector.scale.{layer}", amplitude)
        writer.add_tensor(f"direction.{layer}", direction)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def replay_settings(args, command_builder, tokenizer):
    ends = {tokenizer.ids[name] for name in ("<|im_end|>", "<|endoftext|>") if name in tokenizer.ids}
    command = command_builder(args)
    command[command.index("--eos-ids") + 1] = ",".join(map(str, sorted(ends)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", STRATA_DETERMINISTIC="1", STRATA_WINDOW_WARM="0")
    for name in ("STRATA_TAP", "STRATA_TAP_LAYERS", "STRATA_STEER", "STRATA_STEER_REPLY_ONLY"):
        env.pop(name, None)
    if args.cuda_lib:
        env["LD_LIBRARY_PATH"] = str(args.cuda_lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return command, env, ends


def replay_arm(command, env, ends, work, modes, items, control, name):
    work.mkdir(mode=0o700)
    arm_env = env.copy()
    if control is not None:
        file = work / "direction.gguf"
        write_control_vector(file, *control)
        arm_env["STRATA_STEER"] = str(file)
    requests = [(modes[mode][0].encode(example.text, modes[mode][1]), modes[mode][1]) for mode, example in items]
    outputs, timing = run_requests(
        command, arm_env, requests, work,
        lambda done, total: print(f"{name} · {done}/{total} replies", file=sys.stderr, flush=True),
        guard_gpu=True,
    )
    replies = []
    for (mode, example), output in zip(items, outputs):
        tokens = output["tokens"]
        reading = reply_readings(modes[mode][0].tokenizer, tokens, thinking=mode == "thinking-on",
                                 finish=output["finish"], ends=ends)
        replies.append(output | reading | {"mode": mode, "group": example.group, "prompt": example.text,
                                             "expected": "French" if example.label == 1 else "English",
                                             "generated": len(tokens)})
    return replies, timing


def finish_report(report, root, started):
    report["wallSeconds"] = round(time.monotonic() - started, 3)
    report["gpuSeconds"] = round(sum(run["timing"]["engineSeconds"] for run in report["runs"]), 3)
    (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def run_smoke(args, recording_class, command_builder):
    if not args.engine:
        raise ValueError("Start the smoke with the lab engine.")
    started = time.monotonic()
    training, layers = load_training(args.steering_smoke, recording_class)
    vector, choice = select_steering(training, layers)
    groups = stable_order([example.group for example in training], "steering-smoke")[:4]
    prompts = [next(example for example in training if example.group == group and example.label == label)
               for group in groups for label in (-1, 1)]
    english = [example for example in prompts if example.label == -1]
    modes = {"thinking-on": (ChatPrompt(args.data / PACK), 512),
             "thinking-off": (ChatPrompt(args.data / PACK, thinking=False), 64)}
    command, env, ends = replay_settings(args, command_builder, modes["thinking-on"][0].tokenizer)
    batches = [
        (0., [("thinking-on", row) for row in prompts] + [("thinking-off", row) for row in prompts]),
        (.5, [("thinking-on", row) for row in english]),
        (1., [("thinking-on", row) for row in english] + [("thinking-off", row) for row in english]),
        (2., [("thinking-on", row) for row in english]),
    ]
    report = {"trainingOnly": True, "capture": str(args.steering_smoke), "choice": choice, "groups": groups,
              "requestCaps": {mode: cap for mode, (_, cap) in modes.items()},
              "strengths": [{"multiple": multiple, "layerUnits": multiple * choice["x1"]} for multiple in STRENGTHS],
              "runs": []}
    with gpu_slot(args.lab):
        root = Path(tempfile.mkdtemp(prefix="stage2-training-smoke-", dir=args.lab))
        report["artifact"] = str(root / "report.json")
        print(f"Training smoke artifacts: {root}", file=sys.stderr, flush=True)
        for multiple, items in batches:
            work = root / f"strength-{multiple:g}x"
            control = (choice["layer"], vector, multiple * choice["trainingGapRMS"]) if multiple else None
            replies, timing = replay_arm(command, env, ends, work, modes, items, control, f"{multiple:g}x")
            report["runs"].append({"multiple": multiple, "layerUnits": multiple * choice["x1"],
                                   "timing": timing, "replies": replies})
            (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["trainingReadings"] = smoke_readings(report["runs"][0]["replies"])
    finish_report(report, root, started)


def sweep_arms(reference):
    arms = [(None, "baseline", 0., 16)]
    for layer in SWEEP_LAYERS:
        arms.extend((layer, "learned", multiple, 8) for multiple in (1., 2.))
        arms.append((layer, "random", 2., 8))
        if layer == 10:
            arms.append((layer, "random", 1., 8))
    off = [[reply for reply in run["replies"] if reply["mode"] == "thinking-off"] for run in reference["runs"]]
    off = [replies for replies in off if replies]
    rate = min(1000 * sum(reply["generated"] for reply in replies) / sum(reply["decodeMs"] for reply in replies)
               for replies in off)
    prefill = max(reply["prefillMs"] for replies in off for reply in replies) / 1000
    load = max(run["timing"]["loadSeconds"] for run in reference["runs"])

    def seconds(arms):
        return len(arms) * load + sum(count for _, _, _, count in arms) * (prefill + READ_TOKENS / rate)

    full_estimate = seconds(arms)
    omitted = []
    if full_estimate > 15 * 60:
        omitted = [(16, "random", 2., 8), (34, "random", 2., 8)]
        arms = [arm for arm in arms if arm not in omitted]
    return arms, {"fullSeconds": full_estimate, "plannedSeconds": seconds(arms), "decodeTokensPerSecond": rate,
                  "maxPrefillSeconds": prefill, "maxLoadSeconds": load, "omitted": omitted}


def rescore_smoke(reference, tokenizer):
    ends = {tokenizer.ids[name] for name in ("<|im_end|>", "<|endoftext|>") if name in tokenizer.ids}
    runs = [
        arm | {"replies": [
            row | reply_readings(tokenizer, row["tokens"], thinking=row["mode"] == "thinking-on",
                                 finish=row["finish"], ends=ends)
            for row in arm["replies"]
        ]}
        for arm in reference["runs"]
    ]
    return reference | {"readTokens": READ_TOKENS, "runs": runs, "trainingReadings": smoke_readings(runs[0]["replies"])}


def run_sweep(args, recording_class, command_builder):
    if not args.engine:
        raise ValueError("Start the sweep with the lab engine.")
    started = time.monotonic()
    reference = json.loads(args.smoke_reference.read_text(encoding="utf-8"))
    if not reference["trainingOnly"] or Path(reference["capture"]).resolve() != args.steering_sweep.resolve():
        raise ValueError("The timing reference must be the training smoke from the same capture.")
    arms, estimate = sweep_arms(reference)
    print(f"Estimated GPU time: {estimate['plannedSeconds'] / 60:.1f} minutes across {len(arms)} arms; "
          f"omitted: {estimate['omitted'] or 'none'}.", file=sys.stderr, flush=True)
    training, layers = load_training(args.steering_sweep, recording_class)
    calibrated = calibrate_layers(training, {layer: layers[layer] for layer in SWEEP_LAYERS})
    if len(calibrated) != len(SWEEP_LAYERS):
        raise ValueError("A sweep layer has no usable training direction.")
    used = reference["groups"]
    if len(used) != 4 or set(used) - {example.group for example in training}:
        raise ValueError("The timing reference does not identify the four training problems.")
    remaining = [example.group for example in training if example.group not in used]
    groups = used + stable_order(remaining, "steering-sweep")[:4]
    prompts = [next(example for example in training if example.group == group and example.label == label)
               for group in groups for label in (-1, 1)]
    english = [example for example in prompts if example.label == -1]
    encoder = ChatPrompt(args.data / PACK, thinking=False)
    modes = {"thinking-off": (encoder, READ_TOKENS)}
    command, env, ends = replay_settings(args, command_builder, encoder.tokenizer)
    report = {"trainingOnly": True, "capture": str(args.steering_sweep), "smokeReference": str(args.smoke_reference),
              "estimate": estimate, "groups": groups, "randomSeed": SEED, "readTokens": READ_TOKENS,
              "choices": {layer: choice for layer, (_, choice) in calibrated.items()}, "runs": []}
    rescored = rescore_smoke(reference, encoder.tokenizer)
    with gpu_slot(args.lab):
        root = Path(tempfile.mkdtemp(prefix="stage2-training-sweep-", dir=args.lab))
        report["artifact"] = str(root / "report.json")
        (root / "rescored-smoke.json").write_text(json.dumps(rescored, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Training sweep artifacts: {root}", file=sys.stderr, flush=True)
        (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for layer, source, multiple, count in arms:
            name = "baseline" if layer is None else f"layer-{layer}-{source}-{multiple:g}x"
            control = None
            units = 0.
            if layer is not None:
                vector, choice = calibrated[layer]
                if source == "random":
                    vector = np.random.default_rng([SEED, layer]).standard_normal(vector.size, dtype=np.float32)
                    vector /= rms(vector)
                control = (layer, vector, multiple * choice["trainingGapRMS"])
                units = multiple * choice["x1"]
            items = [("thinking-off", example) for example in (prompts if layer is None else english)]
            replies, timing = replay_arm(command, env, ends, root / name, modes, items, control, name)
            if len(replies) != count:
                raise RuntimeError(f"Expected {count} replies in {name}, got {len(replies)}.")
            report["runs"].append({"layer": layer, "source": source, "multiple": multiple, "layerUnits": units,
                                   "timing": timing, "replies": replies})
            (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    passed, counts = reading_gate(report["runs"][0]["replies"], "answerLanguage")
    report["trainingReading"] = {"meets90Percent": passed, "counts": counts}
    finish_report(report, root, started)
