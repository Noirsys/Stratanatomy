"""Fixed model proof inputs. The label assignment is independent of the results."""

from functools import partial
import json
import sys

import numpy as np

from discovery import Comparison, PROOF_FOLDS, SEED, prompt_key, read_piles, stable_order
from discovery_engine import capture, run_comparison

FRAMES = (
    ("How would you describe {} to a child?", "Comment décrirais-tu {} à un enfant ?"),
    ("Give me three facts about {}.", "Donne-moi trois faits sur {}."),
    ("Write a friendly question about {}.", "Écris une question amicale sur {}."),
    ("Tell me a short story about {}.", "Raconte-moi une courte histoire sur {}."),
    ("What might a beginner ask about {}?", "Que pourrait demander un débutant au sujet de {} ?"),
    ("Invent a title for an article about {}.", "Invente un titre pour un article sur {}."),
    ("List two things you might notice about {}.", "Donne deux choses que tu pourrais remarquer à propos de {}."),
    ("Write one sentence to introduce {}.", "Écris une phrase pour présenter {}."),
    ("How might a photographer approach {}?", "Comment un photographe aborderait-il {} ?"),
    ("Imagine a classroom lesson about {}.", "Imagine une leçon en classe sur {}."),
    ("Suggest a way to learn about {}.", "Propose une façon de se renseigner sur {}."),
    ("Write a short note about {}.", "Écris une courte note sur {}."),
)
SUBJECTS = (
    ("a lighthouse", "un phare"),
    ("a pine forest", "une forêt de pins"),
    ("a village market", "un marché de village"),
    ("a river crossing", "une traversée de rivière"),
    ("a garden pond", "un bassin de jardin"),
    ("a steam train", "un train à vapeur"),
    ("a winter sunset", "un coucher de soleil hivernal"),
    ("a tiny library", "une petite bibliothèque"),
)
CHANCE_NOUNS = ("garden", "train", "forest", "market", "pond", "lighthouse", "school", "harbor", "bridge", "museum")
CHANCE_ADJECTIVES = ("quiet", "small", "remote", "crowded", "familiar", "sunny", "busy", "old")


def proof_piles(name):
    if name == "language":
        pairs = [(fr.format(subject_fr), en.format(subject_en))
                 for en, fr in FRAMES for subject_en, subject_fr in SUBJECTS]
        return tuple("\n".join(f"translation {index + 1}\t{pair[side]}" for index, pair in enumerate(pairs))
                     for side in (0, 1))
    prompts = [en.format(f"a {adj} {noun}")
               for en, _ in FRAMES for noun in CHANCE_NOUNS for adj in CHANCE_ADJECTIVES]
    by_group = {prompt_key(prompt): prompt for prompt in prompts}
    ordered = stable_order(by_group, "proof")
    rng = np.random.default_rng(SEED)
    piles = [[], []]
    # Randomize labels within the fixed folds, with equal piles in each fold.
    # Equal proportions keep fold-specific intercepts from influencing pooled ranks.
    for i in range(PROOF_FOLDS):
        fold = ordered[i::PROOF_FOLDS]
        for pile, half in zip(piles, np.array_split(rng.permutation(fold), 2)):
            pile.extend(by_group[group] for group in half)
    return tuple("\n".join(pile) for pile in piles)


def proof_comparison(name):
    return Comparison(read_piles(*proof_piles(name), limit=None), cross_validated=name == "chance")


def run_proof(args, recording_class, command_builder):
    comparison = proof_comparison(args.proof)
    provider = partial(capture, args, recording_class=recording_class, command_builder=command_builder)

    def progress(done, total):
        if done % 25 == 0 or done == total:
            print(f"Read {done}/{total} prompts", file=sys.stderr, flush=True)

    question = ("Can the model tell French prompts from matched English prompts?" if args.proof == "language"
                else "Can the model tell randomly assigned piles apart?")
    result, current = run_comparison(comparison, comparison.subsets(), provider, progress=progress, question=question)
    result["proof"] = args.proof
    if current:
        result["capture"] = str(current[2])
    print(json.dumps(result, indent=2), flush=True)
    expected = "real" if args.proof == "language" else "no better than chance"
    if result["results"]["all"]["stamp"] != expected:
        raise RuntimeError(f"This proof did not earn the expected stamp ({expected}).")
