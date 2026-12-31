#!/usr/bin/env python3
"""Serve Strata Theatre on loopback and optionally run paired Qwen4 interventions."""
import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit

# Small ridge solves run alongside the local engine in Discovery mode.
if "--discovery" in sys.argv:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXAMPLE = ROOT / "examples/language.json"
sys.path.insert(0, str(ROOT / ".strata/engine/third_party/strata-gguf-py"))


class Recording:
    def __init__(self, trace, prompts=None, *, measure=True):
        rows = defaultdict(list)
        for line in (trace / "index.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            rows[entry["layer"]].append(entry)
        if not rows:
            raise ValueError(f"No completed rows in {trace}")
        self.layers = sorted(rows)
        first = rows[self.layers[0]]
        self.width, self.streams = first[0]["hidden_size"], first[0]["streams"]
        shape = len(first), self.streams, self.width
        self.tensors = {}
        self.measures = {}
        for layer in self.layers:
            if len(rows[layer]) != len(first) or any(e["row"] != i for i, e in enumerate(rows[layer])):
                raise ValueError(f"Incomplete index for layer {layer}")
            if not measure and layer != self.layers[0] and any(
                any(entry[key] != reference[key] for key in
                    ("request", "token_id", "input_token_id", "position", "residual_position", "hidden_size", "streams"))
                for entry, reference in zip(rows[layer], first)
            ):
                raise ValueError(f"Unaligned recording index for layer {layer}")
            tensor = np.memmap(trace / f"layer-{layer}.f16", dtype="<f2", mode="r")
            if tensor.size != math.prod(shape):
                raise ValueError(f"Wrong file size for layer {layer}")
            tensor = tensor.reshape(shape)
            self.tensors[layer] = tensor
            if not measure:
                continue
            metrics = []
            for chunk in np.array_split(tensor, max(1, math.ceil(len(tensor) / 128))):
                x = chunk.astype(np.float32)
                metrics.extend(np.sqrt(np.mean(x * x, axis=2)).tolist())
            self.measures[layer] = metrics
        self.samples = json.loads(prompts.read_text()) if prompts else []
        self.cases = defaultdict(list)
        for i, e in enumerate(first):
            self.cases[e["request"]].append({
                "row": i, "id": e["token_id"], "text": e["token_text"], "position": e["position"],
                "input": e["input_token_id"], "residualPosition": e["residual_position"],
            })

    def catalog(self, enabled):
        return {"layers": self.layers, "width": self.width, "streams": self.streams, "experiment": enabled,
                "cases": [{"id": i, "size": len(tokens),
                           "prompt": self.samples[i]["prompt"].strip() if i < len(self.samples) else ""}
                          for i, tokens in self.cases.items()]}

    def request(self, case):
        tokens = self.cases[case]
        return {"tokens": tokens, "metrics": {l: [self.measures[l][t["row"]] for t in tokens] for l in self.layers}}

    def vector(self, case, token, layer, stream, mode):
        if token < 0 or stream < 0 or stream >= self.streams:
            raise ValueError("Choose a token and stream in this recording.")
        row = self.cases[case][token]["row"]
        if mode == "sample":
            v = self.tensors[layer][row, stream].astype(np.float32)
        elif mode == "random":
            v = np.random.default_rng(20261208).standard_normal(self.width, dtype=np.float32)
        else:
            raise ValueError("Choose a direction source.")
        rms = np.sqrt(np.mean(v * v))
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError("The selected direction has no finite signal.")
        return v / rms


def qwen_engine_command(args):
    pack = args.data / "packs/qwen4-35b-a3b-ud-iq4_xs"
    model = args.data / "models/qwen4-35b-a3b"
    native = model / "trunk40-UD-IQ4_XS.gguf"
    return [str(args.engine), "--serve", "--pack", str(pack), "--native", str(native),
            "--native-dense-gguf", str(native), "--ple-gguf", str(model / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            "--expert-profile", str(model / "expert-profile-40x256.bin"), "--expert-cache", "768",
            "--max-context", "1024", "--prefill", "32", "--vram-reserve-mib", "896", "--kv", "int8",
            "--spec", "2", "--suffix-draft", "0", "--prompt-cache", "0", "--eos-ids", "99999999"]


class Theatre:
    def __init__(self, args):
        self.args = args
        self.recording = Recording(args.trace, args.prompts)
        self.lock = threading.Lock()
        self.job = None
        saved = sorted(args.operations.glob("*/result.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in saved:
            try:
                self.job = json.loads(path.read_text())
                break
            except (OSError, ValueError):
                continue

    def start(self, data):
        if not self.args.engine:
            raise ValueError("Start Theatre with --engine to run interventions.")
        case, token, layer, stream = (int(data[k]) for k in ("case", "token", "layer", "stream"))
        scale, count = float(data["scale"]), int(data["count"])
        if layer not in self.recording.layers or not math.isfinite(scale) or not -100 <= scale <= 100 or not 16 <= count <= 128:
            raise ValueError("Choose a recorded layer, scale from −100 to 100, and 16 to 128 tokens.")
        prompt = str(data.get("prompt", "")).strip()
        if len(prompt) > 800 or (not prompt and not 0 <= case < len(self.recording.samples)):
            raise ValueError("Enter a prompt of up to 800 characters.")
        source_layer, source = int(data["sourceLayer"]), data["direction"]
        direction = self.recording.vector(case, token, source_layer, stream, source)
        with self.lock:
            if self.job and self.job["phase"] not in ("done", "error"):
                raise ValueError("An operation is already running.")
            job_id = secrets.token_hex(6)
            self.job = {"id": job_id, "phase": "loading", "control": "", "steered": "", "count": count,
                        "controlCount": 0, "steeredCount": 0, "layer": layer, "scale": scale,
                        "sourceLayer": source_layer, "sourceToken": token + 1, "sourceStream": stream + 1,
                        "source": source, "case": case}
        thread = threading.Thread(target=self.operate, args=(job_id, case, prompt, direction, layer, scale, count), daemon=True)
        thread.start()
        return {"id": job_id}

    def update(self, **values):
        with self.lock:
            self.job.update(values)

    def status(self):
        with self.lock:
            return dict(self.job) if self.job else None

    def operate(self, job_id, case, prompt, vector, layer, scale, count):
        try:
            self.run_engine(job_id, case, prompt, vector, layer, scale, count)
        except Exception as exc:
            self.update(phase="error", error=str(exc))

    def run_engine(self, job_id, case, prompt, vector, layer, scale, count):
        from gguf import GGUFWriter
        from tokenizers import ByteLevelBPETokenizer

        free = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                         "--format=csv,noheader,nounits"], text=True, timeout=8)
        if int(free.strip()) < 4600:
            raise ValueError(f"The RTX GPU has {free.strip()} MiB free. This replay needs at least 4,600 MiB.")
        pack = self.args.data / "packs/qwen4-35b-a3b-ud-iq4_xs"
        tokenizer = ByteLevelBPETokenizer(str(pack / "tokenizer/vocab.json"), str(pack / "tokenizer/merges.txt"))
        ids = tokenizer.encode(prompt + "\n\n").ids if prompt else self.recording.samples[case]["input"]
        if not ids or len(ids) + count >= 1024:
            raise ValueError("The prompt and replay exceed the 1,024-token context.")
        work = self.args.operations / job_id
        work.mkdir(mode=0o700, parents=True)
        steering = work / "direction.gguf"
        w = GGUFWriter(steering, "controlvector")
        w.add_string("controlvector.model_hint", "qwen4exp")
        w.add_float32(f"controlvector.scale.{layer}", scale)
        w.add_tensor(f"direction.{layer}", vector)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        cmd = qwen_engine_command(self.args)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", STRATA_DETERMINISTIC="1", STRATA_WINDOW_WARM="0",
                   STRATA_TAP_LAYERS=str(layer))
        env.pop("STRATA_STEER", None)
        env.pop("STRATA_STEER_REPLY_ONLY", None)
        if self.args.cuda_lib:
            env["LD_LIBRARY_PATH"] = str(self.args.cuda_lib) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

        series = []
        outputs = []
        for name in ("control", "steered"):
            tap = work / f"{name}-tap"
            arm_env = dict(env, STRATA_TAP=str(tap))
            if name == "steered":
                arm_env["STRATA_STEER"] = str(steering)
            self.update(phase=name)
            tokens = self.run_arm(name, cmd, arm_env, work / f"{name}.log", ids, count, tokenizer)
            outputs.append(tokens)
            trace = Recording(tap / "run-0")
            series.append([round(float(np.linalg.norm(m) / math.sqrt(trace.streams)), 4) for m in trace.measures[layer]])
        diff = next((i + 1 for i, pair in enumerate(zip(*outputs)) if pair[0] != pair[1]), None)
        result = dict(self.status(), phase="done", divergence=diff, series=series, artifact=str(work))
        staged = work / "result.tmp"
        staged.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        staged.replace(work / "result.json")
        self.update(**result)

    def run_arm(self, name, cmd, env, log_path, ids, count, tokenizer):
        with log_path.open("w") as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env,
        ) as proc:
            timer = threading.Timer(120, lambda: proc.kill() if proc.poll() is None else None)
            timer.daemon = True
            timer.start()

            def read():
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"The engine stopped. See {log_path}")
                if line.startswith("ERR "):
                    raise RuntimeError(line.strip()[4:])
                return line

            try:
                while not read().startswith("READY "):
                    pass
                proc.stdin.write(f"GEN {count} {','.join(map(str, ids))}\n")
                proc.stdin.flush()
                tokens = []
                while True:
                    line = read()
                    if line.startswith("T "):
                        tokens.append(int(line.split()[1]))
                        self.update(**{name: tokenizer.decode(tokens), name + "Count": len(tokens)})
                    if line.startswith("DONE "):
                        break
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                if proc.wait(timeout=20):
                    raise RuntimeError(f"The engine exited with an error. See {log_path}")
                if len(tokens) != count:
                    raise RuntimeError(f"The {name} run stopped at {len(tokens)} of {count} tokens. See {log_path}")
                return tokens
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()


def serve(args):
    if args.discovery:
        from discovery_moment_web import push_view
        from discovery_web import Discovery

        app = Discovery(args, Recording, qwen_engine_command)
        files = {"/": ("discovery.html", "text/html"), "/discovery.js": ("discovery.js", "text/javascript"),
                 "/discovery.css": ("discovery.css", "text/css"),
                 "/experiments.js": ("experiments.js", "text/javascript")}
    else:
        app = Theatre(args)
        files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                 "/style.css": ("style.css", "text/css")}
    files["/archivo.woff2"] = ("archivo.woff2", "font/woff2")
    host = f"127.0.0.1:{args.port}"
    origin = f"http://{host}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime if mime.startswith("font/") else mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, obj, status=200):
            self.reply(json.dumps(obj, allow_nan=False).encode(), "application/json", status)

        def valid_host(self):
            if self.headers.get("Host") == host:
                return True
            self.reply_json({"error": f"Open the workbench at {origin}."}, 403)
            return False

        def do_GET(self):
            if not self.valid_host():
                return
            parsed = urlsplit(self.path)
            if parsed.path in files:
                name, mime = files[parsed.path]
                self.reply((HERE / name).read_bytes(), mime)
                return
            try:
                q = parse_qs(parsed.query)
                if args.discovery:
                    if parsed.path == "/api/discovery/setup":
                        self.reply_json({"engine": bool(args.engine), "recorded": bool(args.moment_report)})
                    elif parsed.path == "/api/discovery/job":
                        self.reply_json(app.status(q["id"][0]))
                    elif parsed.path == "/api/discovery/steering-smoke" and args.steering_report:
                        self.reply(args.steering_report.read_bytes(), "application/json")
                    elif parsed.path == "/api/discovery/moment-proof" and args.moment_report:
                        report = json.loads(args.moment_report.read_text())
                        target = {"target": "French"}
                        held_out = push_view(report["heldOut"] | target)
                        training = push_view(report["training"] | target | {"training": True})
                        self.reply_json({"heldOut": held_out, "training": training})
                    else:
                        self.reply_json({"error": "Page not found."}, 404)
                elif parsed.path == "/api/catalog":
                    self.reply_json(app.recording.catalog(bool(args.engine)))
                elif parsed.path == "/api/recording":
                    self.reply_json(app.recording.request(int(q["case"][0])))
                elif parsed.path == "/api/row":
                    case, token, layer = (int(q[k][0]) for k in ("case", "token", "layer"))
                    if token < 0:
                        raise ValueError("Token index must be positive.")
                    row = app.recording.cases[case][token]["row"]
                    tensor = app.recording.tensors[layer][row].astype(np.float32)
                    self.reply_json({"values": tensor.tolist()})
                elif parsed.path == "/api/operation":
                    self.reply_json(app.status())
                else:
                    self.reply_json({"error": "Page not found."}, 404)
            except (ValueError, KeyError, IndexError) as exc:
                self.reply_json({"error": f"Recording data unavailable: {exc}"}, 400)

        def do_POST(self):
            if not self.valid_host():
                return
            paths = ("/api/discovery/preview", "/api/discovery/run", "/api/discovery/push") if args.discovery else ("/api/operation",)
            if self.path not in paths:
                self.reply_json({"error": "Page not found."}, 404)
                return
            if self.headers.get("Origin") != origin or self.headers.get_content_type() != "application/json":
                self.reply_json({"error": "Open the workbench on its local address to start an operation."}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= (512 * 1024 if args.discovery else 4096):
                    raise ValueError("The operation request is too large or empty.")
                data = json.loads(self.rfile.read(length))
                if args.discovery and self.path == "/api/discovery/preview":
                    self.reply_json(app.preview(data))
                elif args.discovery and self.path == "/api/discovery/push":
                    self.reply_json(app.start_push(data), 202)
                else:
                    self.reply_json(app.start(data), 202)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                self.reply_json({"error": str(exc)}, 400)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Strata {'Discovery' if args.discovery else 'Theatre'} is open at {origin}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--prompts", type=Path, help="The matching tap.json from qwen4_residual_check.py")
    parser.add_argument("--engine", type=lambda p: Path(p).resolve(), help="Enable replay with this branch build of strata")
    parser.add_argument("--cuda-lib", type=Path)
    parser.add_argument("--data", type=Path, default=Path.home() / ".local/share/strata/Strata-data")
    parser.add_argument("--operations", type=lambda p: Path(p).resolve(), default=Path.home() / "strata-lab/operations")
    parser.add_argument("--port", type=int)
    parser.add_argument("--discovery", action="store_true", help="Open the question-first comparison page")
    parser.add_argument("--lab", type=Path, default=Path.home() / "strata-lab")
    parser.add_argument("--proof", choices=("language", "chance"), help="Run one Discovery proof and print its results")
    parser.add_argument("--steering-smoke", type=Path, metavar="CAPTURE", help="Run the eight-prompt training smoke")
    parser.add_argument("--steering-sweep", type=Path, metavar="CAPTURE", help="Run the five-layer training sweep")
    parser.add_argument("--reply-only-smoke", type=Path, metavar="CAPTURE", help="Check and run the reply-only training smoke")
    parser.add_argument("--smoke-reference", type=Path, metavar="REPORT", help="Timing and group reference for the training sweep")
    parser.add_argument("--sweep-reference", type=Path, metavar="REPORT", help="Saved sweep report for the reply-only smoke")
    parser.add_argument("--steering-report", type=Path, metavar="REPORT", help="Show a saved training smoke on the page")
    parser.add_argument("--moment-proof", type=Path, metavar="DIR", help="Repeat the Stage 2b reply-moment proof")
    parser.add_argument("--moment-held-reference", type=Path, metavar="DIR", help="Reference for the held-out repeat")
    parser.add_argument("--moment-report", type=Path, metavar="REPORT", help="Show the saved moment proof on the page")
    options = parser.parse_args()
    runs = [options.proof, options.steering_smoke, options.steering_sweep, options.reply_only_smoke, options.moment_proof]
    if (any(runs) or options.steering_report or options.moment_report) and not options.discovery:
        parser.error("Discovery options require --discovery")
    if options.discovery and options.moment_report is None and EXAMPLE.is_file():
        options.moment_report = EXAMPLE
    if options.steering_report and not options.steering_report.is_file():
        parser.error("--steering-report must be a saved report file")
    if options.moment_report and not options.moment_report.is_file():
        parser.error("--moment-report must be a saved report file")
    if sum(bool(run) for run in runs) > 1:
        parser.error("Choose one run at a time")
    if options.steering_sweep and (not options.smoke_reference or not options.smoke_reference.is_file()):
        parser.error("--steering-sweep needs a saved --smoke-reference report")
    if options.reply_only_smoke and (not options.sweep_reference or not options.sweep_reference.is_file()):
        parser.error("--reply-only-smoke needs a saved --sweep-reference report")
    if options.moment_proof and not options.moment_held_reference:
        parser.error("--moment-proof needs --moment-held-reference")
    if not options.discovery and options.trace is None:
        parser.error("--trace is required for Theatre")
    if options.port is None:
        options.port = 8771 if options.discovery else 8769
    if options.engine and not os.access(options.engine, os.X_OK):
        parser.error("--engine must be an executable Strata GGUF build")
    if any(runs):
        if options.moment_proof:
            from discovery_moment_proof import run_moment_proof as run
        elif options.reply_only_smoke:
            from discovery_reply_smoke import run_reply_smoke as run
        elif options.steering_sweep:
            from discovery_steer import run_sweep as run
        elif options.steering_smoke:
            from discovery_steer import run_smoke as run
        else:
            from discovery_proof import run_proof as run

        try:
            run(options, Recording, qwen_engine_command)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            parser.exit(1, f"{exc}\n")
    else:
        serve(options)
