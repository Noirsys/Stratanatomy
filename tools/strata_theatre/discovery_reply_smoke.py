"""Training-only parity checks and 160-token smoke for the reply-only control."""

import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

from discovery import SEED
from discovery_engine import ChatPrompt, gpu_slot
from discovery_steer import PACK, calibrate_layers, load_training, replay_arm, replay_settings, reply_readings, rms

WINDOWS = (96, 160)
REPLY_COUNTER = re.compile(
    r"^STRATA_STEER_REPLY_ONLY: prompt=(\d+) prefix_steered=(\d+) last_prompt_steered=(\d+) "
    r"decode_steered=(\d+) decode_windows=(\d+) max_decode_rows=(\d+)$", re.MULTILINE,
)


def smoke_arms(reference):
    arms = [("baseline", None, "baseline", 0.)]
    arms.extend(("reply-only", layer, source, multiple) for layer in (10, 16)
                for multiple in (1., 2.) for source in ("learned", "random"))
    arms.extend(("all-positions", layer, source, multiple) for layer, multiple in ((10, 1.), (10, 2.), (16, 1.))
                for source in ("learned", "random"))
    relevant = [run for run in reference["runs"] if run["layer"] in (None, 10, 16)]
    rate = min(1000 * sum(row["generated"] for row in run["replies"]) / sum(row["decodeMs"] for row in run["replies"])
               for run in relevant)
    prefill = max(row["prefillMs"] for run in relevant for row in run["replies"]) / 1000
    load = max(run["timing"]["loadSeconds"] for run in relevant)

    def seconds(arms):
        return (len(arms) + 1) * load + (len(arms) + 1) * 8 * prefill + (len(arms) * 160 + 96) * 8 / rate

    full = seconds(arms)
    omitted = [arm for arm in arms if arm[0] == "all-positions" and arm[1] == 10] if full > 900 else []
    arms = [arm for arm in arms if arm not in omitted]
    return arms, {"fullSeconds": full, "plannedSeconds": seconds(arms), "omitted": omitted,
                  "decodeTokensPerSecond": rate, "maxPrefillSeconds": prefill, "maxLoadSeconds": load}


def read_counters(log, replies):
    counters = [dict(zip(("prompt", "prefixSteered", "lastPromptSteered", "decodeSteered", "decodeWindows",
                          "maxDecodeRows"), map(int, values))) for values in REPLY_COUNTER.findall(log)]
    if len(counters) != len(replies):
        raise RuntimeError("The reply-only engine did not log one steering counter per reply.")
    for result, counter in zip(replies, counters):
        count = result["generated"] - 1
        if (count < 0 or counter["prefixSteered"] != 0 or counter["lastPromptSteered"] != 1
                or counter["decodeSteered"] != count or counter["decodeWindows"] != count
                or counter["maxDecodeRows"] != int(count > 0)):
            raise RuntimeError(f"Unexpected reply-only row counts for {result['group']}: {counter}")
    return counters


def first_difference(a, b):
    return next((index for index, pair in enumerate(zip(a, b), 1) if pair[0] != pair[1]),
                min(len(a), len(b)) + 1 if len(a) != len(b) else None)


def run_reply_smoke(args, recording_class, command_builder):
    old_binary = args.lab / "bin/strata-branch"
    if not args.engine or args.engine.resolve() == old_binary.resolve():
        raise ValueError("Use the new reply-only binary. The stable strata-branch binary serves the page.")
    old_hash = hashlib.md5(old_binary.read_bytes()).hexdigest()
    started = time.monotonic()
    reference = json.loads(args.sweep_reference.read_text(encoding="utf-8"))
    if not reference["trainingOnly"] or Path(reference["capture"]).resolve() != args.reply_only_smoke.resolve():
        raise ValueError("The sweep reference must be training-only and use the same capture.")
    arms, estimate = smoke_arms(reference)
    print(f"Estimated GPU time including parity: {estimate['plannedSeconds'] / 60:.1f} min; "
          f"omitted: {estimate['omitted'] or 'none'}.", file=sys.stderr, flush=True)
    source_arm = next(run for run in reference["runs"] if (run["layer"], run["source"], run["multiple"]) == (10, "learned", 1.))
    if reference["readTokens"] != 96 or len(source_arm["replies"]) != 8 or len(set(reference["groups"])) != 8:
        raise ValueError("The sweep reference needs eight training problems and the saved layer-10 96-token arm.")
    training, layers = load_training(args.reply_only_smoke, recording_class)
    prompts = {row.group: row for row in training if row.label == -1}
    if set(reference["groups"]) - prompts.keys():
        raise ValueError("The sweep groups must all come from training.")
    english = [prompts[group] for group in reference["groups"]]
    if [row.text for row in english] != [row["prompt"] for row in source_arm["replies"]]:
        raise ValueError("The reference arm prompt order does not match the eight training prompts.")
    calibrated = calibrate_layers(training, {layer: layers[layer] for layer in (10, 16)})
    encoder = ChatPrompt(args.data / PACK, thinking=False)
    command, env, ends = replay_settings(args, command_builder, encoder.tokenizer)
    items = [("thinking-off", prompt) for prompt in english]
    report = {"trainingOnly": True, "capture": str(args.reply_only_smoke), "engine": str(args.engine),
              "oldEngineMd5Before": old_hash, "groups": reference["groups"], "randomSeed": SEED, "windows": WINDOWS,
              "estimate": estimate, "choices": {layer: choice for layer, (_, choice) in calibrated.items()}, "runs": []}

    def save():
        (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with gpu_slot(args.lab):
        root = Path(tempfile.mkdtemp(prefix="stage2-reply-only-smoke-", dir=args.lab))
        report["artifact"] = str(root / "report.json")
        print(f"Reply-only smoke artifacts: {root}", file=sys.stderr, flush=True)
        save()
        work = root / "parity-all-positions"
        vector, choice = calibrated[10]
        capture_path = Path(reference.get("rawCaptureReport", args.sweep_reference))
        old_control = capture_path.parent / "layer-10-learned-1x/direction.gguf"
        if not old_control.is_file():
            raise ValueError("The saved parity arm is missing its nonzero control vector.")
        parity, timing = replay_arm(command, env, ends, work, {"thinking-off": (encoder, 96)}, items,
                                    (10, vector, choice["trainingGapRMS"]), "parity-all-positions")
        differences = [first_difference(saved["tokens"], current["tokens"])
                       for saved, current in zip(source_arm["replies"], parity)]
        same_vector = (work / "direction.gguf").read_bytes() == old_control.read_bytes()
        report["defaultParity"] = {"replies": len(parity), "firstDifferences": differences,
                                   "identicalControl": same_vector, "timing": timing}
        save()
        if not same_vector or any(pos is not None for pos in differences):
            raise RuntimeError("The new binary with reply-only unset did not reproduce the saved nonzero arm.")

        for scope, layer, source, multiple in arms:
            name = "baseline" if layer is None else f"{scope}-layer-{layer}-{source}-{multiple:g}x"
            work = root / name
            arm_env = env | ({"STRATA_STEER_REPLY_ONLY": "1"} if scope == "reply-only" else {})
            control, units = None, 0.
            if layer is not None:
                vector, choice = calibrated[layer]
                if source == "random":
                    vector = np.random.default_rng([SEED, layer]).standard_normal(vector.size, dtype=np.float32)
                    vector /= rms(vector)
                control = (layer, vector, multiple * choice["trainingGapRMS"])
                units = multiple * choice["x1"]
            replies, timing = replay_arm(command, arm_env, ends, work, {"thinking-off": (encoder, max(WINDOWS))},
                                         items, control, name)
            for row in replies:
                readings = {str(size): reply_readings(
                    encoder.tokenizer, row["tokens"][:size], thinking=False, ends=ends, read_tokens=size,
                    finish="length" if row["generated"] > size else row["finish"],
                ) for size in WINDOWS}
                row.update(readings[str(max(WINDOWS))], readings=readings)
            result = {"scope": scope, "layer": layer, "source": source, "multiple": multiple, "layerUnits": units,
                      "timing": timing, "replies": replies}
            if scope == "reply-only":
                result["rowCounters"] = read_counters((work / "engine.log").read_text(), replies)
            report["runs"].append(result)
            save()

        scoped = next(run for run in report["runs"] if (run["scope"], run["layer"], run["source"], run["multiple"])
                      == ("reply-only", 10, "learned", 1.))
        full = next((run for run in report["runs"] if (run["scope"], run["layer"], run["source"], run["multiple"])
                     == ("all-positions", 10, "learned", 1.)), None)
        cap = 160 if full else 96
        comparison = full["replies"] if full else source_arm["replies"]
        differences = [first_difference(a["tokens"][:cap], b["tokens"][:cap])
                       for a, b in zip(comparison, scoped["replies"])]
        report["replyOnlyCheck"] = {"comparedWindow": cap, "replies": len(differences), "firstDifferences": differences,
                                    "checkedCounters": sum(len(run.get("rowCounters", [])) for run in report["runs"])}
    report["oldEngineMd5After"] = hashlib.md5(old_binary.read_bytes()).hexdigest()
    report["wallSeconds"] = round(time.monotonic() - started, 3)
    report["gpuSeconds"] = round(timing_sum(report), 3)
    save()
    if report["oldEngineMd5After"] != old_hash:
        raise RuntimeError("The stable binary changed during the run.")
    if not any(pos is not None for pos in differences):
        raise RuntimeError("The reply-only run did not change any of the compared tokens.")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def timing_sum(report):
    return report["defaultParity"]["timing"]["engineSeconds"] + sum(run["timing"]["engineSeconds"] for run in report["runs"])
