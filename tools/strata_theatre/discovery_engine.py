"""Read the state after a templated prompt with one generated token per request."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import threading
import time
import uuid

from discovery import analyze

LAYERS = tuple(range(40))
CONTEXT = 1024


class ChatPrompt:
    def __init__(self, pack, *, thinking=True):
        root = Path(__file__).resolve().parents[2] / ".strata"
        sys.path[:0] = [str(root / "terminal"), str(root / "terminal/tools")]
        from serve.frontend import ChatTemplate
        from strata_tokenizer import Tokenizer

        path = pack / "tokenizer"
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        tokens = [""] * len(vocab)
        for token, index in vocab.items():
            tokens[index] = token
        config = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
        types = json.loads((path / "token_type.json").read_text(encoding="utf-8"))
        merges = (path / "merges.txt").read_text(encoding="utf-8").splitlines()
        self.tokenizer = Tokenizer(tokens, merges, types, config["pre"], config["special_ids"])
        template = ChatTemplate(path / "chat_template.jinja")
        marker = "STRATA_DISCOVERY_USER_CONTENT"
        rendered = template.render([{"role": "user", "content": marker}],
                                   add_generation_prompt=True, enable_thinking=thinking)
        self.prefix, suffix = rendered.split(marker)
        self.final_marker = "<think>" if thinking else "</think>"
        ending = "<think>" if thinking else "<think></think>"
        if not suffix.endswith("<|im_start|>assistant\n" + ending):
            raise ValueError("The model's chat format did not open the selected reply mode.")
        self.suffix = suffix

    def encode(self, text, max_new=1):
        end = len(self.prefix) + len(text)
        ids = self.tokenizer.encode(self.prefix + text + self.suffix, parse_special=True,
                                    plain=((len(self.prefix), end),))
        if ids[-1] != self.tokenizer.ids[self.final_marker]:
            raise ValueError("The prompt did not end at the thinking marker.")
        if len(ids) + max_new > CONTEXT:
            raise ValueError(f"A prompt uses {len(ids)} tokens with its chat format. Shorten it to fit {CONTEXT - max_new}.")
        return ids


def gpu_query(query, scope="gpu"):
    return subprocess.check_output(
        ["nvidia-smi", "--id=0", f"--query-{scope}={query}", "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).splitlines()


@contextmanager
def gpu_slot(lab):
    lab.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (lab / ".discovery-gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another discovery run is using the GPU. Try again when it finishes.") from exc
        for row in gpu_query("pid,used_gpu_memory", "compute-apps"):
            pid, used = (value.strip() for value in row.split(","))
            if not used.isdecimal() or int(used) > 1024:
                raise ValueError(f"The GPU is busy. Process {pid} reports {used} MiB. Try again when it finishes.")
        free = int(gpu_query("memory.free")[0])
        if free < 4600:
            raise ValueError(f"The GPU has {free:,} MiB free. This model run needs at least 4,600 MiB free.")
        yield


def sample_vram(pid, stop, peak):
    while not stop.is_set():
        try:
            used = int(gpu_query("memory.used")[0])
            peak["deviceMiB"] = max(peak.get("deviceMiB", 0), used)
            for row in gpu_query("pid,used_gpu_memory", "compute-apps"):
                process, memory = (value.strip() for value in row.split(","))
                if process == str(pid) and memory.isdecimal():
                    peak["engineMiB"] = max(peak.get("engineMiB", 0), int(memory))
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            pass
        stop.wait(.25)


def check_steering_gpu(pid=None):
    blender = subprocess.run(["pgrep", "-a", "-i", "-x", "blender"], capture_output=True, text=True, timeout=4)
    if blender.returncode == 0:
        raise RuntimeError(f"Blender started: {blender.stdout.strip()}")
    if blender.returncode != 1:
        raise RuntimeError(f"Could not check for Blender: {blender.stderr.strip()}")
    for row in gpu_query("pid,process_name,used_gpu_memory", "compute-apps"):
        process, name, memory = (value.strip() for value in row.split(",", 2))
        if Path(name).name.lower().startswith("blender"):
            raise RuntimeError(f"Blender is using the GPU: PID {process}, {memory} MiB")
        if process != str(pid) and (not memory.isdecimal() or int(memory) > 1024):
            raise RuntimeError(f"Another compute process is using {memory} MiB: {name} (PID {process})")


def run_requests(command, env, requests, work, progress, *, guard_gpu=False):
    if guard_gpu:
        check_steering_gpu()
    starts = time.monotonic()
    with (work / "engine.log").open("w", encoding="utf-8") as log, subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
        text=True, encoding="utf-8",
    ) as process:
        pending = Queue()
        stop = threading.Event()
        peak = {}

        def read_stdout():
            for line in process.stdout:
                pending.put(line.rstrip())
            pending.put(None)

        reader = threading.Thread(target=read_stdout, daemon=True)
        sampler = threading.Thread(target=sample_vram, args=(process.pid, stop, peak), daemon=True)
        reader.start()
        sampler.start()
        interference = []

        def watch():
            while not stop.is_set():
                try:
                    check_steering_gpu(process.pid)
                except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
                    interference.append(str(exc))
                    if process.poll() is None:
                        process.kill()
                    return
                stop.wait(.75)

        watcher = threading.Thread(target=watch, daemon=True) if guard_gpu else None
        if watcher:
            watcher.start()

        def until(prefix, timeout):
            deadline = time.monotonic() + timeout
            tokens = []
            while True:
                try:
                    line = pending.get(timeout=max(0, deadline - time.monotonic()))
                except Empty as exc:
                    raise RuntimeError("The model timed out. See the engine log for this capture.") from exc
                if line is None or line.startswith("ERR "):
                    raise RuntimeError(f"The model stopped before finishing. {line or 'See the capture log.'}")
                if line.startswith("T "):
                    tokens.append(int(line.split()[1]))
                if line.startswith(prefix):
                    return tokens, line.split()

        try:
            until("READY ", 120)
            ready = time.monotonic()
            generated = []
            for index, (ids, count) in enumerate(requests):
                process.stdin.write(f"GEN {count} " + ",".join(map(str, ids)) + "\n")
                process.stdin.flush()
                tokens, done = until("DONE ", max(60, count))
                if len(tokens) != int(done[1]) or len(tokens) > count:
                    raise RuntimeError("The model reported an inconsistent reply length.")
                generated.append({"tokens": tokens, "prefillMs": float(done[3]), "decodeMs": float(done[4]),
                                  "finish": done[5]})
                progress(index + 1, len(requests))
            process.stdin.write("QUIT\n")
            process.stdin.flush()
            if process.wait(timeout=20):
                raise RuntimeError("The model exited with an error. See the engine log.")
        except (RuntimeError, OSError) as exc:
            if interference:
                raise RuntimeError(f"Stopped the run. {interference[0]}") from exc
            raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            stop.set()
            sampler.join(timeout=17)
            reader.join(timeout=2)
            if watcher:
                watcher.join(timeout=13)
        if interference:
            raise RuntimeError(f"Stopped the run. {interference[0]}")
    return generated, {
        "loadSeconds": round(ready - starts, 3),
        "engineSeconds": round(time.monotonic() - starts, 3),
        "peakVRAM": peak,
    }


def run_engine(command, env, prompt_ids, work, progress):
    outputs, timing = run_requests(command, env, [(ids, 1) for ids in prompt_ids], work, progress)
    if any(len(output["tokens"]) != 1 for output in outputs):
        raise RuntimeError("The model did not finish a one-token request.")
    return [output["tokens"][0] for output in outputs], timing


def capture(args, texts, progress, *, recording_class, command_builder):
    if not args.engine:
        raise ValueError("Start Discovery with its lab engine to compare prompts.")
    text_encoder = ChatPrompt(args.data / "packs/qwen4-35b-a3b-ud-iq4_xs")
    unique = list(dict.fromkeys(texts))
    indices = {prompt: i for i, prompt in enumerate(unique)}
    order = [indices[text] for text in texts]
    ids = [text_encoder.encode(text) for text in unique]
    with gpu_slot(args.lab):
        capture_root = args.lab / "captures"
        capture_root.mkdir(mode=0o700, exist_ok=True)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        work = capture_root / name
        work.mkdir(mode=0o700)
        env = dict(os.environ, STRATA_TAP=str(work / "tap"), STRATA_TAP_LAYERS="all",
                   CUDA_VISIBLE_DEVICES="0", STRATA_DETERMINISTIC="1", STRATA_WINDOW_WARM="0")
        env.pop("STRATA_STEER", None)
        env.pop("STRATA_STEER_REPLY_ONLY", None)
        if args.cuda_lib:
            env["LD_LIBRARY_PATH"] = str(args.cuda_lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        output, timing = run_engine(command_builder(args), env, ids, work, progress)
    traces = list((work / "tap").glob("run-*"))
    if len(traces) != 1:
        raise RuntimeError("The model did not produce a single recording for this capture.")
    recording = recording_class(traces[0], measure=False)
    validate_capture(recording, ids, output)
    (work / "capture.json").write_text(json.dumps({
        "prompts": [{"prompt": text, "input": prompt, "output": [token]}
                    for text, prompt, token in zip(unique, ids, output)],
        "timing": timing,
    }), encoding="utf-8")
    return recording, order, work, timing


def validate_capture(recording, ids, output):
    if (tuple(recording.layers) != LAYERS or (recording.streams, recording.width) != (4, 2048)
            or set(recording.cases) != set(range(len(ids)))):
        raise RuntimeError("The recording does not have the expected requests and model layers.")
    for i, prompt in enumerate(ids):
        tokens = recording.cases[i]
        if (len(tokens) != 1 or tokens[0]["row"] != i or tokens[0]["input"] != prompt[-1]
                or tokens[0]["residualPosition"] != len(prompt) - 1
                or tokens[0]["position"] != len(prompt) or tokens[0]["id"] != output[i]):
            raise RuntimeError(f"Recording row {i + 1} is not aligned with its prompt.")


def run_comparison(comparison, subsets, load_capture, previous=None, progress=lambda *_: None, *, question=""):
    import numpy as np

    started = time.monotonic()
    needed = any(comparison.sufficient(rows) for rows in subsets.values())
    current = previous if needed else None
    if needed and current is None:
        current = load_capture([example.text for example in comparison.examples], progress)
    layers = {}
    if current:
        recording, order, work, timing = current
        layers = (recording.tensors if order == list(range(len(order)))
                  else {layer: tensor[order] for layer, tensor in recording.tensors.items()})
        if not all(np.isfinite(layer).all() for layer in layers.values()):
            raise RuntimeError("The model recording contains invalid values.")
    results = {}
    vectors_to_save = {}
    for name, rows in subsets.items():
        result, vectors = analyze(comparison, rows, layers)
        result.pop("examples")
        results[name] = result
        vectors_to_save.update({f"{name}_{layer}": vector for layer, vector in vectors.items()})
    metadata = {"question": question, "results": results, "wallSeconds": round(time.monotonic() - started, 3)}
    if current:
        metadata.update(timing=timing, reusedCapture=previous is not None)
        result_id = uuid.uuid4().hex[:12]
        if vectors_to_save:
            np.savez(work / f"directions-{result_id}.npz", **vectors_to_save)
        if comparison.test_folds is None:
            assignment = [{"test": bool(test)} for test in comparison.held_out]
        else:
            assignment = [{"testFold": int(fold)} for fold in comparison.test_folds]
        evidence = metadata | {
            "examples": [{"captureRow": row, "group": example.group, "pile": "A" if example.label == 1 else "B", **split}
                         for row, example, split in zip(order, comparison.examples, assignment)],
            "subsets": {name: rows.tolist() for name, rows in subsets.items()},
        }
        (work / f"result-{result_id}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return metadata, current
