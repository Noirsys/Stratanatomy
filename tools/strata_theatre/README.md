# Stratanatomy · Theatre and Discovery

Inspect a Qwen4 residual recording, then intervene on one layer and compare two continuations on the same prompt. The viewer reads recorded FP16 activations. The replay uses a local branch build of the Strata GGUF engine with `STRATA_TAP` and `STRATA_STEER`.

## Start

From the Stratanatomy root after [preparing and building the engine](../../README.md#build-the-engine), with an existing trace:

```sh
python3 tools/strata_theatre/server.py \
  --trace "$out/tap/run-0" \
  --prompts "$out/tap.json" \
  --engine "$PWD/build/strata" \
  --cuda-lib "$CUDA_HOME/lib64"
```

Open [the local theatre](http://127.0.0.1:8769). Python needs NumPy and tokenizers. The listener binds to IPv4 loopback. Ctrl+C stops it. The viewer can also open a different `run-N` from a successful tap capture. Pass its matching JSON from the check script to show the original prompts. For an inspection-only instance, leave off `--engine` and `--cuda-lib`. See the [recording and build instructions](../../docs/QWEN4_RESIDUAL_TAP.md).

## Explore and intervene

- Pick a recording and play, scrub, or click the signal map. The arrow keys on the map move the probe across tokens and layers. **Find a spike** jumps to a local maximum.
- Each layer shows four bands, one per residual stream. Color uses log-scaled RMS activation. **Within each layer** makes variations easier to see. **Across layers** lets you compare absolute strength on a common scale. A column holds the state that predicted the displayed token.
- The cross-section shows the signed coordinates of the selected layer and token. Pick a stream to use as the direction. The selected stream and seeded random options both have unit RMS before scaling. Choose the target layer and set a signed strength. The engine adds the scaled direction to all four streams at that layer while reading the prompt and generating.
- **Run operation** replays the same prompt with steering off and on. The result reports the first different emitted token and plots the measured RMS at the operated layer in both arms. A replay uses the locally prepared UD-IQ4_XS model and the same GGUF PLE artifact as the validation runs. The optional prompt override uses plain text tokenization.

Activation strength measures magnitude. An intervention tests what a chosen direction changes under the chosen prompt and setup. The recordings and replay do not establish a named internal reasoning feature.

Replay logs, steering GGUF files, and the paired activation traces are saved under `~/strata-lab/operations` by default. Set `--operations` to retain them elsewhere. Runs are serialized and can take several seconds to load weights and generate both arms.

## Discovery

Discovery is an opt-in page at [127.0.0.1:8771](http://127.0.0.1:8771). It compares prompts with the local Qwen4 pack and records one row per prompt. It uses NumPy, Jinja2 and the Strata tokenizer from this checkout.

```sh
python3 tools/strata_theatre/server.py --discovery \
  --engine "$PWD/build/strata" \
  --cuda-lib "$CUDA_HOME/lib64"
```

The page opens with starter experiments, defined in [experiments.js](experiments.js). Each fills both piles with matched prompts. Pile A carries a style instruction and pile B is the plain question that later gets pushed. “Wait…” instead compares moments within replies to the same puzzles. Only French has a recorded result, loaded from `examples/language.json` unless `--moment-report` names another file.

Paste one prompt per line. To keep related prompts together, paste each as a problem name, a tab, then the prompt. Discovery sets aside whole problems for testing. Inspect examples from the learning set before running. A filter shows both what it keeps and the opposite selection, with the same problem split. When it applies to one pile, the other pile is the reference for both selections. Repeated comparisons on the same split are exploratory because earlier scores can influence which filter you try next.

The score is how often the reader puts A ahead of B. When both piles share problems, the main score compares pairs within each problem. Each result shows the number of lines and problems, a 95% range, and scores from shuffled labels and words alone. The range spans both the group bootstrap and the score plus or minus 1.96 times the spread (standard deviation) of the shuffled scores. The model result uses grouped cross-validation to pick a layer before it looks at the test set. The shuffle repeats that choice 256 times. The words-only score counts words and punctuation on the same split.

Add `--proof language` or `--proof chance` to the launch command to run one fixed proof and print its results. The language proof uses 96 matched French/English pairs. The chance proof puts 960 English prompts in five folds by problem, then randomly assigns 96 per fold to each pile. Every prompt is scored once. In each fold, layer selection, reader fitting and words-only fitting use only the other four folds. Every label shuffle repeats that procedure. The group bootstrap uses all 960 held-out predictions. Captures in `~/strata-lab/captures/` include token IDs, layer rows, split assignments, run timings, and sampled peak GPU memory. Regular comparisons also save their training directions. To run just the CPU checks:

```sh
OPENBLAS_NUM_THREADS=2 python3 -m unittest discover -s tools/strata_theatre -p 'test_discovery*.py'
```

### Steering training smoke

Add `--steering-smoke CAPTURE` to the Discovery launch command to replay eight training prompts from the saved language capture. The run reads the training activations to choose a layer and a strength equal to the average gap between the piles. The push acts while the model reads the prompt and writes the reply. Thinking-on runs have a 512-token cap, and thinking-off runs have a 64-token cap. The report records the opening in each part of the reply, language calls, broken replies, token timings, and the measured strength.

To inspect before and after replies without a GPU run, start Discovery with `--steering-report REPORT.json` and open [the training smoke view](http://127.0.0.1:8771/?steering-smoke). This view shows which opening the scorer saw. The held-out check will first require the scorer to recognize at least 90% of the unpushed replies in each language.

### Steering layer sweep

Add `--steering-sweep CAPTURE --smoke-reference REPORT.json` to replay the eight training problems with thinking off and a 96-token cap. The sweep starts with both languages and no push. It compares learned and seeded random directions at five layers, scaled to each layer’s training gap. It saves the fresh results and a rescored copy of the earlier smoke.

The language reader uses stopwords on each sentence or line and recognizes non-Latin scripts. The language with the most words in recognizable segments is the main call. Another language is shown as mixed when it accounts for at least a quarter of those words. A third language gets its own named call. Loops and garbled replies are flagged as broken. Language names or mentions of the system prompt are recorded separately.

The reader also records a sustained switch anywhere in the window. Consecutive segments need at least eight words in the new language, or 12 characters for CJK. The majority-language call remains in the JSON alongside the switch reading.

### Reply-only training smoke

Use the new reply-only binary with `--reply-only-smoke CAPTURE --sweep-reference REPORT.json`. The smoke verifies the saved 96-token nonzero arm with the switch unset, then replays the same eight training English prompts at 160 tokens. The saved report contains readings at 96 and 160 tokens, and the reply-only engine’s prompt and decode counters. The original run used a separate, earlier build for its baseline.

### Reply moments

Choose moments instead of prompts to compare model replies. Use all eligible rows or filter by a token and offset. Keep all replies from a given problem together; use the same problem name followed by a tab on both sides. Select a push layer before testing. A push can affect the entire sequence or start at the last prompt token. Compare unmodified answers, learned pushes and random controls together. Answers are scored automatically only when the piles differ by language. For tone, style or any other trait, the page shows the answers side by side and leaves the judgment to you. Some exploratory strengths have no random arm; the page does not call them evidence.

The [bundled example](../../examples/language.json) is a display extract, not the full internal experiment archive. `--moment-proof` compares a new run against earlier captures, requiring two reference directories, full token sequences, timings and `directions.npz`. Those are not bundled. The example loads by default; use `--moment-report` for a different report, or the interactive page for new comparisons. Keep all captures private: prompts, token IDs, replies and intermediate states may be sensitive.
