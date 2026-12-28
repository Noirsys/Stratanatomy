"""Replay moment-pile directions with a matched random direction."""

from collections import Counter

import numpy as np

from discovery import SEED
from discovery_steer import replay_arm, reply_readings, rms

SCOPES = ("all-positions", "reply-only")


def moment_grid(x1, scopes=SCOPES):
    low, middle, high = (.5, 1., 2.) if x1 > .45 else (1., 2., 4.)
    return [(scope, source, multiple)
            for multiple, sources in ((middle, ("learned", "random")), (high, ("learned", "random")), (low, ("learned",)))
            for scope in scopes for source in sources]


def replay_moment_arm(command, env, ends, root, encoder, examples, layer, direction, arm, windows,
                      *, thinking=False):
    scope, source, multiple = arm
    mode = "thinking-on" if thinking else "thinking-off"
    vector, info = direction
    control = None
    if source == "random":
        vector = np.random.default_rng([SEED, layer]).standard_normal(vector.size, dtype=np.float32)
        vector /= rms(vector)
    if source != "baseline":
        control = (layer, vector, multiple * info["trainingGapRMS"])
    name = "baseline" if control is None else f"{scope}-layer-{layer}-{source}-{multiple:g}x"
    if scope == "reply-only" and control is not None:
        env = env | {"STRATA_STEER_REPLY_ONLY": "1"}
    replies, timing = replay_arm(command, env, ends, root / name, {mode: (encoder, max(windows))},
                                 [(mode, example) for example in examples], control, name)
    tokenizer = encoder.tokenizer
    for reply in replies:
        reply["readings"] = {
            str(window): reply_readings(tokenizer, reply["tokens"][:window], thinking=thinking,
                                       finish="length" if reply["generated"] > window else reply["finish"],
                                       ends=ends, read_tokens=window)
            for window in windows
        }
        reply["strayClose"] = not thinking and tokenizer.ids["</think>"] in reply["tokens"]
    return {
        "name": name, "scope": scope, "layer": layer, "source": source, "multiple": multiple,
        "layerUnits": multiple * info["x1"], "timing": timing, "replies": replies,
        "windows": {str(window): arm_calls(replies, window, tokenizer.ids["</think>"], thinking) for window in windows},
    }


def arm_calls(replies, window, close_token, thinking):
    calls = Counter()
    broken = stray = 0
    for reply in replies:
        reading = reply["readings"][str(window)]
        call = reading["answerCall"]
        if call == "Other language":
            call = f"Other ({reading['answerLanguage']})"
        calls[call] += 1
        broken += bool(reading["broken"])
        stray += not thinking and close_token in reply["tokens"][:window]
    return {"calls": dict(calls), "broken": broken, "strayClose": stray, "total": len(replies)}


def french_count(arm, window):
    return arm["windows"][str(window)]["calls"].get("French", 0)


def push_stamp(baseline, learned, random, target, window):
    """Apply the Stage 2b language bar to independent test problems."""
    if random is None or not target:
        return "too few to tell"
    replies = learned["replies"]
    total = len(replies)
    if total < 48 or len({reply["group"] for reply in replies}) != total:
        return "too few to tell"

    def matches(arm):
        return sum(reply["readings"][str(window)]["answerLanguage"] == target
                   and not reply["readings"][str(window)]["broken"] for reply in arm["replies"])

    before, pushed, control = map(matches, (baseline, learned, random))
    if before == 0 and pushed * 48 >= 43 * total and control * 48 <= 2 * total:
        return "real"
    if pushed <= max(before, control):
        return "no better than chance"
    return "too few to tell"
