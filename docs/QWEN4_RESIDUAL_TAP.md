# Qwen4 residual tap and steering

This is a research feature for the single-GPU, single-sequence Linux CUDA GGUF engine. The validation pack was Unsloth Qwen4-35B-A3B UD-IQ4_XS. The PLE table came from the installed Unsloth UD-Q4_K_XL second shard, as it does in the local IQ4_XS run configuration.

For interactive inspection and paired steering replays, open [Strata Theatre](../tools/strata_theatre/README.md).

## Trace format

Set `STRATA_TAP=/absolute/path/to/traces` when starting the engine. Select zero-based layers with `STRATA_TAP_LAYERS=8,16,24,32,39`. Use `all` or leave the layer setting unset for all 40 layers. Each engine process creates a new `run-N` subdirectory.

Each selected layer writes `layer-N.f16`. It contains consecutive little-endian FP16 rows with shape `[rows, 4, 2048]` for this model. The four hyper-connection streams are stored in order. Each row occupies 16,384 bytes. In `index.jsonl`, `row` is the zero-based offset in that layer file, and `request` identifies the generation inside the process. The sidecar carries the emitted token ID, its decoded token text, and its position, plus the actual input token ID and residual position. Token text is decoded one piece at a time. A piece that contains only part of a UTF-8 character can show a replacement character. Token IDs preserve the exact sequence.

The trace is **aligned to the prediction**. An emitted token at position `p` is predicted by the residual at `p - 1`. The first row comes from the last prompt token and the last row comes from the penultimate output token. Capturing the final output token’s own residual would require an extra forward pass. Use `input_token_id` and `residual_position` when aligning activations to the tokens physically processed by the layers.

The hook is in [the verifier patch](../patches/qwen4-tap-steer.patch) (`engine/src/core/verify.cpp`, post-FFN step). The GGUF engine usually folds the FFN write into the next hyper-connection read. The tap applies the write to a scratch row, applies any active steering vector to that scratch row, and converts the result to FP16. Only rows corresponding to emitted tokens are saved. Up to 16 tokens across all selected layers share a pinned device-to-host transfer, with a final flush at each request boundary. With both options unset, decode graphs get no trace nodes and there are no trace allocations, transfers or writes.

## Steering format

Set `STRATA_STEER=/absolute/path/to/vector.gguf`. The file uses GGUF architecture `controlvector` and one F32 tensor named `direction.N` for each zero-based layer to steer. Each tensor contains 2,048 elements for this model. `controlvector.scale` defaults to 1. A `controlvector.scale.N` entry overrides that scale for its layer. The engine adds the scaled vector to each of the four residual streams after the selected layer's FFN write. It applies to prompt processing and decode through the existing control-vector implementation. A vector whose scaled values are all zero is skipped.

Set `STRATA_STEER_REPLY_ONLY=1` alongside `STRATA_STEER` in `--serve` to start the push at the final prompt token, which predicts the first reply token. Earlier prompt tokens are read with the vector disabled. Each generation logs the numbers of steered prefix, final-prompt, and decode rows. Prompt state reuse is disabled in this mode because a token that was pushed as part of one reply may become an earlier prompt token in the next request.

## Reproduce the comparison

Run `./prepare.sh` from the Stratanatomy root first. For parity testing, also build an unmodified copy of the pinned commit (not today’s moving `main`) in a separate directory. These example flags target the RTX 3060 Ti.

```sh
cmake -G Ninja -S .strata/engine -B build \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_PORTABLE=ON \
  -DSTRATA_BUILD_INKLING2=OFF
cmake --build build --target strata -j 8
```

The check script uses the engine's normal `--serve` protocol, so it needs neither an HTTP listener nor an installed-engine change. It uses Python with NumPy and tokenizers plus the repository's GGUF module. Run the GPU arms sequentially and pass `--data` if the installed model files are elsewhere.

```sh
export PYTHONPATH="$PWD/.strata/engine/third_party/strata-gguf-py"
out=$(mktemp -d)
python3 tools/qwen4_residual_check.py vectors --out "$out"
python3 tools/qwen4_residual_check.py main --out "$out" --engine /path/to/main/strata
for arm in off tap zero random; do
  python3 tools/qwen4_residual_check.py "$arm" --out "$out" --engine /path/to/branch/strata
done
OPENBLAS_NUM_THREADS=4 python3 tools/qwen4_residual_check.py check --out "$out"
```

## Recorded validation on an RTX 3060 Ti

The runs used the RTX 3060 Ti 8 GB with NVIDIA driver 595.99.02, 62 GiB of system RAM, CUDA 13.0.88 and main commit `209be8e612f987e3f1ccb76f74e2dd16368106eb`. The engine used one slot, 1,024 context cells, int8 KV and deterministic greedy decoding with suffix drafting disabled. The three fixed prompts in the check script ran for 200 tokens each. The separate random-vector check used the first prompt with scale 100 at layer 39.

### A, B and D. Token identity and steering

```text
main vs off, prompt 1: 200/200 equal
main vs off, prompt 2: 200/200 equal
main vs off, prompt 3: 200/200 equal
off vs tap, prompt 1: 200/200 equal
off vs tap, prompt 2: 200/200 equal
off vs tap, prompt 3: 200/200 equal
off vs zero, prompt 1: 200/200 equal
off vs zero, prompt 2: 200/200 equal
off vs zero, prompt 3: 200/200 equal
off vs random, prompt 1: 0/200 equal, first difference at token 1
```

The random vector changed the continuation from ‘Building a wooden sailboat by hand is a rewarding journey’ to repetitions of ‘Avi’. The zero vector was given the same scale and skipped by the engine. The random-vector loop is a disruption check, not a useful behavior change.

Each file contained 600 rows, or 9,830,400 bytes per layer. There were 3,000 sidecar rows across five layers. The sidecar token IDs and positions matched the engine's generated sequence and the preceding inputs.

```text
layer 8: (600, 4, 2048), nonfinite 0, row L2 min/mean/max 2.4238/6.2629/10.5082
layer 16: (600, 4, 2048), nonfinite 0, row L2 min/mean/max 7.9344/13.5442/24.3862
layer 24: (600, 4, 2048), nonfinite 0, row L2 min/mean/max 20.7491/38.6441/56.3842
layer 32: (600, 4, 2048), nonfinite 0, row L2 min/mean/max 67.8875/110.1077/144.0754
layer 39: (600, 4, 2048), nonfinite 0, row L2 min/mean/max 152.1180/211.1816/811.9037
```

### C. Final-layer logit lens

The checker reloaded the layer-39 FP16 rows and applied the GGUF's per-stream RMSNorm, hyper-connection mixer and Q6_K output head, with the head input quantized to Q8_1. The check runs independently on the CPU. It used the first 20 emitted tokens from each of the three prompts. The first prompt's rows and the full match count are below.

```text
lens row 0: top 29149, emitted 29149
lens row 1: top 264, emitted 264
lens row 2: top 21664, emitted 21664
lens row 3: top 28443, emitted 28443
lens row 4: top 36516, emitted 36516
lens row 5: top 539, emitted 539
lens row 6: top 1375, emitted 1375
lens row 7: top 369, emitted 369
lens row 8: top 264, emitted 264
lens row 9: top 39639, emitted 39639
lens row 10: top 11285, emitted 11285
lens row 11: top 421, emitted 421
lens row 12: top 8211, emitted 8211
lens row 13: top 303, emitted 303
lens row 14: top 264, emitted 264
lens row 15: top 24279, emitted 24279
lens row 16: top 321, emitted 321
lens row 17: top 17077, emitted 17077
lens row 18: top 25460, emitted 25460
lens row 19: top 7339, emitted 7339
logit lens: 60/60 matched
```

The CLI smoke run also completed with `STRATA_TAP_LAYERS=all`.

```text
all layers CLI: 40 files, 49152 bytes each, tokens [29149, 264, 21664]
cli-steered, all layers: 40 files, 49152 bytes each, tokens [194956, 194956, 194956]
```

### E. Decode speed

The same 200-token sailboat prompt was run twice per setting on the branch binary, reversing the order for the second pair. All four runs used 1,024 resident expert slots and produced the same tokens. The rates come from the decode time in the engine's `DONE` lines.

| Pair | Tap off | Tap on |
| --- | ---: | ---: |
| 1 | 42.423 tok/s in 4,714.4 ms | 37.590 tok/s in 5,320.5 ms |
| 2 | 33.586 tok/s in 5,954.9 ms | 34.802 tok/s in 5,746.8 ms |
| Combined | 37.491 tok/s | 36.143 tok/s |

The combined throughput was 3.60% lower with the tap. The direction reversed between pairs, so this is a timing observation from four runs on a shared display GPU. For this timing comparison, run the `off` and `tap` arms with `--first-prompt-only --expert-cache 1024` and use a different `--out` directory per pair.

### Changed files

| File | Added | Removed | Change |
| --- | ---: | ---: | --- |
| `engine/cmake/strata_gpu_engine.cmake` | 4 | 0 | Include the feature in Linux CUDA builds |
| `engine/include/strata/artifact/gguf_reader.hpp` | 10 | 8 | Allow the tap to load the complete token vocabulary |
| `engine/include/strata/core/residual_tap.hpp` | 38 | 0 | Trace interface and buffers |
| `engine/include/strata/core/verify.hpp` | 8 | 0 | Connect a trace to the verifier |
| `engine/src/core/residual_tap.cpp` | 208 | 0 | Layer selection, staging, batched transfer and sidecar |
| `engine/src/core/verify.cpp` | 10 | 0 | Copy the completed residual at the post-FFN hook |
| `engine/src/program/generate.cpp` | 158 | 8 | Environment setup, vector loading and emission-aligned writes |
| `tools/qwen4_residual_check.py` | 209 | 0 | Repeatable parity, steering, timing and logit-lens checks |

### Limits

This measured one Unsloth quantization and one GPU with the engine's single-request protocol and CLI. HTTP transport, multiple slots or GPUs, other backends, image prompts, speculative drafting, and the Loop adapter were outside the validation. Prediction alignment leaves the final emitted token's own residual unmeasured. The system CUDA 12.0 compiler failed to build the unmodified GGUF engine in `iq_kernels.cu`. Both comparison binaries were built with the same private CUDA 13.0 toolkit. [NVIDIA CUDA 13.0 Update 2 release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/)

The raw traces and binaries are not part of this release. The [language example](../examples/language.json) is a separate steering experiment.
