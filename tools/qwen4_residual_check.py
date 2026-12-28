#!/usr/bin/env python3
"""Reproduce the Qwen4 UD-IQ4_XS residual tap and steering checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

PROMPTS = [
    "Write a detailed account of building a wooden sailboat by hand. Start with the workshop and continue through the first launch.\n\n",
    "Solve carefully: A farmer has a rectangular garden with perimeter 84 meters. Its length is twice its width plus three meters. Find the dimensions and explain all your checks.\n\n",
    "Continue this story with at least eight paragraphs: On the last morning of summer, Mara took the long path over the dunes because the lighthouse had gone quiet.\n\n",
]


def run(arm, exe, root, outdir, expert_cache, first_prompt_only):
    from tokenizers import ByteLevelBPETokenizer

    pack = root / "packs/qwen4-35b-a3b-ud-iq4_xs"
    model = root / "models/qwen4-35b-a3b"
    tok = ByteLevelBPETokenizer(str(pack / "tokenizer/vocab.json"), str(pack / "tokenizer/merges.txt"))
    args = [
        exe, '--serve', '--pack', str(pack), '--native', str(model / 'trunk40-UD-IQ4_XS.gguf'),
        '--native-dense-gguf', str(model / 'trunk40-UD-IQ4_XS.gguf'),
        '--ple-gguf', str(model / 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'),
        '--expert-profile', str(model / 'expert-profile-40x256.bin'), '--expert-cache', str(expert_cache),
        '--max-context', '1024', '--prefill', '32', '--vram-reserve-mib', '768', '--kv', 'int8',
        '--spec', '2', '--suffix-draft', '0', '--prompt-cache', '0', '--eos-ids', '99999999',
    ]
    env = {k: v for k, v in os.environ.items() if k not in ('STRATA_TAP', 'STRATA_TAP_LAYERS', 'STRATA_STEER', 'STRATA_STEER_REPLY_ONLY')}
    env.update(STRATA_WINDOW_WARM='0', STRATA_DETERMINISTIC='1')
    if arm == 'tap':
        env.update(STRATA_TAP=str(outdir / 'tap'), STRATA_TAP_LAYERS=os.getenv('STRATA_TAP_LAYERS', '8,16,24,32,39'))
    if arm in ('zero', 'random'):
        env['STRATA_STEER'] = str(outdir / (arm + '.gguf'))
    rows = []
    with (outdir / f'{arm}.stderr').open('w') as log, (outdir / f'{arm}.stdout').open('w') as protocol, subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env,
    ) as proc:
        try:
            def line():
                text = proc.stdout.readline()
                if not text:
                    raise RuntimeError(f'engine exited: {proc.poll()}')
                protocol.write(text)
                protocol.flush()
                if text.startswith('ERR '):
                    raise RuntimeError(text.strip())
                return text.rstrip()
            while not line().startswith('READY '):
                pass
            prompts = PROMPTS[:1] if first_prompt_only or arm in ('smoke', 'random') else PROMPTS
            for prompt in prompts:
                ids = tok.encode(prompt).ids
                start = time.monotonic()
                n = 3 if arm == 'smoke' else 200
                proc.stdin.write(f"GEN {n} {','.join(map(str, ids))}\n")
                proc.stdin.flush()
                got = []
                while True:
                    response = line()
                    if response.startswith('T '):
                        got.append(int(response.split()[1]))
                    if response.startswith('DONE '):
                        assert len(got) == n, (len(got), response)
                        done = response.split()
                        item = dict(prompt=prompt, input=ids, output=got, text=tok.decode(got), done=response,
                                    decode_tps=n * 1000 / float(done[4]), wall_s=time.monotonic() - start)
                        rows.append(item)
                        (outdir / f'{arm}.json').write_text(json.dumps(rows, indent=2))
                        print(f'{arm}: {response}; {item["decode_tps"]:.3f} tok/s; first 12: {got[:12]}', flush=True)
                        break
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            assert proc.wait(timeout=60) == 0
        finally:
            if proc.poll() is None:
                proc.kill()


def make_vectors(outdir):
    import numpy as np
    from gguf import GGUFWriter

    for name, vector in (
        ("zero", np.zeros(2048, dtype=np.float32)),
        ("random", np.random.default_rng(20261208).standard_normal(2048, dtype=np.float32)),
    ):
        writer = GGUFWriter(outdir / f"{name}.gguf", "controlvector")
        writer.add_string("controlvector.model_hint", "qwen4exp")
        writer.add_float32("controlvector.scale.39", 100.0)
        writer.add_tensor("direction.39", vector)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


def check(outdir, model, trace):
    import numpy as np
    from gguf import GGUFReader, dequantize

    arms = {k: json.loads((outdir / f"{k}.json").read_text()) for k in ("main", "off", "tap", "zero", "random")}
    for lhs, rhs in (("main", "off"), ("off", "tap"), ("off", "zero"), ("off", "random")):
        for i, (left, right) in enumerate(zip(arms[lhs], arms[rhs])):
            different = [j for j, (a, b) in enumerate(zip(left["output"], right["output"])) if a != b]
            print(f"{lhs} vs {rhs}, prompt {i + 1}: {200 - len(different)}/200 equal"
                  + (f", first difference at token {different[0] + 1}" if different else ""))
            assert bool(different) == (rhs == "random")
    for k in ("off", "tap"):
        samples = arms[k]
        rates = " ".join(f'{s["decode_tps"]:.3f}' for s in samples)
        total_ms = sum(float(s["done"].split()[4]) for s in samples)
        print(f"{k} tok/s: {rates}; aggregate {600000 / total_ms:.3f}")
    print(f'off sample: {arms["off"][0]["text"][:220]!r}')
    print(f'random sample: {arms["random"][0]["text"][:220]!r}')

    entries = [json.loads(line) for line in (trace / "index.jsonl").read_text().splitlines()]
    model_data = GGUFReader(model)
    layers = sorted({e["layer"] for e in entries})
    expected = [(req, token) for req, sample in enumerate(arms["tap"]) for token in sample["output"]]
    for layer in layers:
        ix = [e for e in entries if e["layer"] == layer]
        assert [(e["request"], e["token_id"]) for e in ix] == expected
        assert [e["row"] for e in ix] == list(range(len(expected)))
        for req, sample in enumerate(arms["tap"]):
            span = ix[req * 200:(req + 1) * 200]
            assert [e["input_token_id"] for e in span] == sample["input"][-1:] + sample["output"][:-1]
            assert [e["position"] for e in span] == list(range(len(sample["input"]), len(sample["input"]) + 200))
            assert all(e["residual_position"] + 1 == e["position"] for e in span)
        hc, width = ix[0]["streams"], ix[0]["hidden_size"]
        values = np.fromfile(trace / f"layer-{layer}.f16", dtype="<f2").reshape(len(expected), hc, width)
        bad = np.count_nonzero(~np.isfinite(values))
        norms = np.linalg.norm(values.astype(np.float32).reshape(len(expected), -1), axis=1)
        print(f"layer {layer}: {values.shape}, nonfinite {bad}, row L2 min/mean/max "
              f"{norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}")
        assert bad == 0

    # Recompute the final mixer and the quantized head from the saved FP16 rows alone.
    # The engine's projection weights are dequantized to BF16, and the LM head's input to Q8_1.
    assert layers[-1] == 39
    ids = [i * 200 + j for i in range(3) for j in range(20)]
    x = values[ids].astype(np.float32)
    tensors = {t.name: t for t in model_data.tensors if t.name.startswith("output")}
    epsilon = model_data.fields["qwen4exp.attention.layer_norm_rms_epsilon"].contents()

    def bf16(values):
        bits = values.view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)

    def weight(name):
        tensor = tensors[f"output_hc_{name}.weight"]
        return dequantize(tensor.data, tensor.tensor_type)

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    x = x / np.sqrt(np.mean(x * x, axis=2, keepdims=True) + epsilon) * weight("norm").reshape(hc, width)
    lo = x.reshape(-1, hc * width) @ bf16(weight("down")).T / hc
    gate = sigmoid((lo * sigmoid(lo)) @ bf16(weight("up")).T)
    mixed = (x * gate.reshape(-1, hc, width)).mean(axis=1)
    block = mixed.reshape(-1, width // 32, 32)
    scale = np.max(np.abs(block), axis=2, keepdims=True) / 127
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
    act = (np.round(block * inv) * scale.astype(np.float16).astype(np.float32)).reshape(-1, width)
    head = tensors["output.weight"]
    best_scores = np.full(len(ids), -np.inf)
    best_ids = np.full(len(ids), -1)
    for start in range(0, head.data.shape[0], 4096):
        w = dequantize(head.data[start:start + 4096], head.tensor_type)
        scores = act @ w.T
        local_ids = np.argmax(scores, axis=1)
        local_best = scores[np.arange(len(ids)), local_ids]
        changed = local_best > best_scores
        best_scores[changed] = local_best[changed]
        best_ids[changed] = start + local_ids[changed]
    target = [expected[i][1] for i in ids]
    for i, predicted, emitted in zip(ids, best_ids, target):
        print(f"lens row {i}: top {predicted}, emitted {emitted}")
    matches = np.count_nonzero(best_ids == target)
    print(f"logit lens: {matches}/{len(ids)} matched")
    assert matches == len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("smoke", "main", "off", "tap", "zero", "random", "vectors", "check"))
    parser.add_argument("--data", type=Path, default=Path.home() / ".local/share/strata/Strata-data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--expert-cache", type=int, default=2048)
    parser.add_argument("--first-prompt-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.arm == "vectors":
        make_vectors(args.out)
    elif args.arm == "check":
        native = args.data / "models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf"
        check(args.out, native, args.trace or args.out / "tap/run-0")
    else:
        if args.engine is None:
            parser.error("--engine is required for generation")
        run(args.arm, str(args.engine.resolve()), args.data, args.out, args.expert_cache, args.first_prompt_only)


if __name__ == "__main__":
    main()
