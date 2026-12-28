"""The Stage 2b parity, training and held-out checks through Discovery's moment code."""

import json
from pathlib import Path
import tempfile
import time

import numpy as np

from discovery import SEED
from discovery_engine import ChatPrompt, gpu_slot
from discovery_moment_push import SCOPES, french_count, moment_grid, replay_moment_arm
from discovery_moments import DEFAULT_PUSH_LAYER, Moments, capture_moments, cosine, moment_direction
from discovery_proof import proof_comparison
from discovery_reply_smoke import first_difference, read_counters
from discovery_steer import PACK, replay_settings

LAYER = DEFAULT_PUSH_LAYER
TAP_LAYERS = (4, 6, 8, 10, 12, 16, 20, 24)
GPU_BUDGET_SECONDS = 30 * 60


def token_parity(actual, reference):
    if len(actual) != len(reference) or any(a["group"] != b["group"] for a, b in zip(actual, reference)):
        raise ValueError("The reference reply order does not match the proof inputs.")
    differences = [(a["group"], first_difference(b["tokens"], a["tokens"]), a["tokens"], b["tokens"])
                   for a, b in zip(actual, reference)]
    first = next(((group, pos, new, old) for group, pos, new, old in differences if pos is not None), None)
    detail = None
    if first:
        group, pos, new, old = first
        index = pos - 1
        detail = {"group": group, "token": pos, "actual": new[index] if index < len(new) else None,
                  "reference": old[index] if index < len(old) else None}
    return {"identical": sum(pos is None for _, pos, _, _ in differences), "total": len(actual),
            "firstDifference": detail}


def training_gate(runs):
    for scope in SCOPES:
        by_source = {run["source"]: run for run in runs if run["scope"] == scope and run["multiple"] == 2}
        if len(by_source) == 2:
            learned, random = by_source["learned"], by_source["random"]
            if any(french_count(learned, window) < 3 or french_count(random, window) > 1 for window in (96, 160)):
                raise RuntimeError(f"The {scope} training x2 arm missed its French-count bar.")


def project_gpu_seconds(used, held_out_runs, reference_runs):
    """Scale the remaining held-out estimate by the observed per-arm slowdown."""
    reference = {(arm["source"], arm["multiple"]): arm["timing"]["engineSeconds"] for arm in reference_runs}
    measured = sum(arm["timing"]["engineSeconds"] for arm in held_out_runs)
    archived = sum(reference.pop((arm["source"], arm["multiple"])) for arm in held_out_runs)
    return used + sum(reference.values()) * measured / archived


def proof_rows(training_reference, proof_reference):
    comparison = proof_comparison("language")
    training = {(row.group, row.label): row for row, test in zip(comparison.examples, comparison.held_out) if not test}
    groups = training_reference["groups"]
    english, french = ([training[group, label] for group in groups] for label in (-1, 1))
    held_out = [row for row, test in zip(comparison.examples, comparison.held_out) if test and row.label == -1]
    if len(set(groups)) != 8 or [row.group for row in held_out] != proof_reference["groups"] or len(held_out) != 48:
        raise ValueError("The saved proof groups do not match the fixed language split.")
    return english, french, held_out


def run_moment_proof(args, recording_class, command_builder):
    if not args.engine:
        raise ValueError("Set the reply-only lab engine with --engine.")
    reference_dir = args.moment_proof
    training_reference = json.loads((reference_dir / "report.json").read_text())
    proof_reference = json.loads((args.moment_held_reference / "report.json").read_text())
    english, french, held_out = proof_rows(training_reference, proof_reference)
    with np.load(reference_dir / "directions.npz") as directions:
        saved_direction = directions[f"L{LAYER}"]
    encoder = ChatPrompt(args.data / PACK, thinking=False)
    command, env, ends = replay_settings(args, command_builder, encoder.tokenizer)
    started = time.monotonic()
    with gpu_slot(args.lab):
        root = Path(tempfile.mkdtemp(prefix="stage2b-moments-", dir=args.lab))
        print(f"Artifacts at {root}", flush=True)
        report = {"engine": str(args.engine), "layer": LAYER, "tapLayers": TAP_LAYERS, "seed": SEED,
                  "training": {"runs": [], "groups": [row.group for row in english]},
                  "heldOut": {"runs": [], "groups": [row.group for row in held_out]}}

        def save():
            timings = [run["timing"] for phase in ("training", "heldOut") for run in report[phase]["runs"]]
            if "captureTiming" in report:
                timings.append(report["captureTiming"])
            report["gpuSeconds"] = round(sum(t["engineSeconds"] for t in timings), 3)
            report["wallSeconds"] = round(time.monotonic() - started, 3)
            report["peakVRAM"] = {key: max((t["peakVRAM"].get(key, 0) for t in timings), default=0)
                                  for key in ("deviceMiB", "engineMiB")}
            partial = root / "report-partial.json"
            partial.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            partial.replace(root / "report.json")

        def run_arm(phase, examples, arm, windows):
            run = replay_moment_arm(command, env, ends, root / phase, encoder, examples, LAYER, direction, arm, windows)
            if arm[0] == "reply-only" and arm[1] != "baseline":
                run["rowCounters"] = read_counters((root / phase / run["name"] / "engine.log").read_text(), run["replies"])
            report[phase]["runs"].append(run)
            save()
            print(f"{phase} {run['name']} {run['windows']}", flush=True)
            return run

        try:
            work = root / "capture"
            work.mkdir()
            for phase in ("training", "heldOut"):
                (root / phase).mkdir()
            capture_examples = english + french
            recording, replies, timing = capture_moments(
                args, capture_examples, {1: Moments(), -1: Moments()}, TAP_LAYERS, work,
                lambda done, total: print(f"Capture {done}/{total}", flush=True),
                recording_class=recording_class, command_builder=command_builder,
            )
            report["captureTiming"] = timing
            report["captureReplies"] = replies
            report["captureParity"] = token_parity(replies, training_reference["captureReplies"])
            direction = moment_direction(recording.tensors[LAYER], replies)
            report["direction"] = direction[1]
            report["directionCosine"] = cosine(direction[0], saved_direction)
            np.savez(root / "directions.npz", **{f"L{LAYER}": direction[0]})
            save()
            print(f"Parity {report['captureParity']}, cosine {report['directionCosine']}, x1 {direction[1]['x1']}", flush=True)
            if (report["captureParity"]["identical"] != 16 or report["directionCosine"] is None
                    or report["directionCosine"] < .99 or abs(direction[1]["x1"] / .1146 - 1) > .02):
                raise RuntimeError("Capture parity missed its bar.")
            if any(r["answerCall"] != ("French" if r["label"] == 1 else "English") for r in replies):
                raise RuntimeError("The unpushed training replies missed the language reading check.")

            baseline = ("all-positions", "baseline", 0)
            trained_arms = moment_grid(direction[1]["x1"])
            training_ref_arms = {(r["scope"], r["source"], r["multiple"]): r for r in training_reference["runs"]
                                 if r["layer"] == LAYER}
            for arm in [baseline, *trained_arms]:
                run = run_arm("training", english, arm, (96, 160))
                if arm in training_ref_arms:
                    run["referenceParity"] = token_parity(run["replies"], training_ref_arms[arm]["replies"])
                save()
                training_gate(report["training"]["runs"])

            held_refs = {(run["source"], run["multiple"]): run for run in proof_reference["runs"]}
            arms = [baseline] + [("all-positions", source, multiple)
                                 for multiple in (2, 1, 4) for source in ("learned", "random")]
            for arm in arms:
                run = run_arm("heldOut", held_out, arm, (96,))
                run["referenceParity"] = token_parity(run["replies"], held_refs[arm[1:]]["replies"])
                save()
                by_arm = {(r["source"], r["multiple"]): r for r in report["heldOut"]["runs"]}
                if french_count(by_arm["baseline", 0], 96):
                    raise RuntimeError("The held-out baseline exceeded 0/48 French.")
                if arm[1:] == ("random", 2):
                    if french_count(by_arm["learned", 2], 96) < 43 or french_count(run, 96) > 2:
                        raise RuntimeError("The held-out x2 arms missed the French-count bar.")
                    estimate = project_gpu_seconds(report["gpuSeconds"], report["heldOut"]["runs"],
                                                   proof_reference["runs"])
                    if estimate > GPU_BUDGET_SECONDS:
                        report["budgetCut"] = {"projectedGpuSeconds": round(estimate, 3),
                                               "heldOutMultiplesOmitted": [1, 4]}
                        break
            report["passed"] = True
        except Exception as exc:
            report["stoppedEarly"] = str(exc)
            raise
        finally:
            save()
