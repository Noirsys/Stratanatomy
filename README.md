# Stratanatomy

**Reach inside a model and push. Change one layer, then compare the answer with a control.**

![Discovery: a stack of 40 layers with one pushed out](docs/discovery.png)

Stratanatomy is a local research workbench for **Qwen4-35B-A3B**. Show the model two kinds of examples, measure how its inner state differs between them, then add that difference back in while it answers something new. Making it answer in French was the first thing we tried. It is not the only thing you can try.

![Discovery's experiment list: French, Pirate, Rhyme, Self-doubt, Gloom, Talk to a five-year-old, Wait, and Your own idea](docs/discovery-experiments.png)

French has a [recorded result](#can-the-same-english-question-get-an-answer-in-french). The others are starting points that load with matched prompts but have not been tested yet.

There are two views:

- **Discovery** compares two groups of prompts or reply moments, learns a direction from their differences and tests it on examples held out by problem. It can replay the same prompt with no intervention, the learned direction and a random direction of the same strength.
- **Theatre** lets you scrub through a recorded reply, select a token and examine four streams of model state.

It adds activation recording and steering to a pinned version of [Strata](https://github.com/Niko1221/Strata). The intervention lasts for the run; it never rewrites the model weights.

## Try the recorded experiment

No GPU, model download or engine build required. Use Linux with Python 3.12 and Git. From the repository root:

```sh
git clone https://github.com/Noirsys/Stratanatomy.git
cd Stratanatomy
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/strata_theatre/server.py --discovery
```

Open **[127.0.0.1:8771](http://127.0.0.1:8771/)**. Step through all 48 recorded French comparisons, or load another starter experiment and check its piles. The French result is a replay of saved answer excerpts, not live generation. The other experiments have no recorded result, and running them needs the [engine](#build-the-engine). Stop with Ctrl+C.

### Can the same English question get an answer in French?

The training set was eight matched English/French prompt pairs. We averaged states from the model's own replies, not just the last token of each prompt. At zero-based layer 16 we applied twice the measured training gap while the model read the question and wrote its answer. The model saw the same English prompt in all three conditions. Thinking was off; the scoring window was 96 tokens.

| Condition | Replies classified as French |
| --- | ---: |
| Unmodified | 0 / 48 |
| Learned direction | **47 / 48** |
| Same-strength random direction | 0 / 48 |

The remaining steered answer was unclassified. These are [heuristic language calls](tools/strata_theatre/discovery_language.py), not grades for fluency or correctness. A reply can mix languages. The result is specific to this pack, layer, direction and test set. It does not establish a universal language switch. The [example](examples/language.json) contains the matched prompts, answer openings and labels for these arms, not full traces or a trained vector.

![Discovery: 0, 47 and 0 of 48 answers in French, with one question shown side by side](docs/discovery-result.png)

## Prepare the source and run the checks

```sh
./prepare.sh
OPENBLAS_NUM_THREADS=2 python -m unittest discover -s tools/strata_theatre -p 'test_discovery*.py'
```

`prepare.sh` fetches [Strata at 209be8e](https://github.com/Niko1221/Strata/tree/209be8e612f987e3f1ccb76f74e2dd16368106eb) into a fresh `.strata/`, applies the [seven-file engine patch](patches/qwen4-tap-steer.patch) and verifies the complete resulting engine tree against `a4bcdd82e3a6c1e804f7e6fe61a5919803cb08db`. It refuses to overwrite an existing checkout. It does not install Strata, change your current engine or fetch weights. One tokenizer integration test skips without a local model pack. The example test rechecks the split and counts from the saved labels; it does not repeat the GPU experiment.

## Build the engine

For new experiments: Linux, NVIDIA CUDA, a compatible C++ toolchain, CMake 3.24+, Ninja and a prepared Strata Qwen4 UD-IQ4_XS pack. The recorded test used an RTX 3060 Ti (8 GB), 62 GiB system RAM and CUDA 13.0. The system CUDA 12.0 compiler failed on an upstream kernel. Set `CUDACXX` if needed and change architecture `86` for your card.

```sh
cmake -G Ninja -S .strata/engine -B build \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_PORTABLE=ON \
  -DSTRATA_BUILD_INKLING2=OFF
cmake --build build --target strata -j 4
```

Use [Strata's model setup](https://github.com/Niko1221/Strata/tree/209be8e612f987e3f1ccb76f74e2dd16368106eb#readme) to prepare the Unsloth **UD-IQ4_XS** pack. This version expects these paths relative to `~/.local/share/strata/Strata-data` (override with `--data /absolute/path`):

```text
packs/qwen4-35b-a3b-ud-iq4_xs/    # prepared pack including tokenizer/
models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf
models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
models/qwen4-35b-a3b/expert-profile-40x256.bin
```

The second shard supplies the lookup table even for IQ4_XS. Check the files before launching. Use the patched binary, not the regular Strata launcher. If your build places it elsewhere, change `ENGINE` below. Run one GPU job at a time.

```sh
export ENGINE="$PWD/build/strata"
python tools/strata_theatre/server.py --discovery --engine "$ENGINE"
```

Open [Discovery](http://127.0.0.1:8771/). Load a starter experiment, or put one prompt per line in each pile. Prefix related lines with a common problem name and a tab to keep them together. Inspect the examples before comparing. A high score means the groups are distinguishable, not that pushing the difference will control behavior. Check the words-only and shuffled baselines.

![Theatre showing the four streams of five sampled layers and the token they predicted](docs/theatre.png)

*Theatre, captured before its headings moved to the new typeface. The layout is the same.*

To record a sample for [Theatre](http://127.0.0.1:8769/), stop Discovery and run:

```sh
out=$(mktemp -d)
python tools/qwen4_residual_check.py tap --out "$out" --engine "$ENGINE" --expert-cache 768
python tools/strata_theatre/server.py --trace "$out/tap/run-0" --prompts "$out/tap.json" --engine "$ENGINE"
```

## Limits and data handling

- Single GPU, one sequence, the specified GGUF pack. The engine runs via a local subprocess. There is no hosted inference service here.
- The web UI binds to IPv4 loopback. Keep it local. Traces, saved comparisons and logs can contain prompt and reply text. Check `~/strata-lab/` and your chosen trace directory before sharing anything. Recording every layer writes about 640 KiB per generated token before metadata.
- A bright cell measures magnitude, not intent. A large intervention can simply break generation. The **real** label on a replay means the comparison passed the [specified test](tools/strata_theatre/discovery_moment_push.py), not a claim about what a model thinks.
- [Workbench guide](tools/strata_theatre/README.md) · [Trace format, alignment, controls and recorded validation](docs/QWEN4_RESIDUAL_TAP.md)

## Credits

Stratanatomy is an independent Noirsys Research Group project built on Niko1221 and the Strata contributors' work. It is not an official Strata release. The [MIT license](LICENSE) retains the upstream notice. This repository distributes the research extension, not the upstream application, CUDA libraries or model weights. Upstream dependencies and model files retain their own terms.
