"""Grouped, held-out comparisons for the question-first Theatre page."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import re

import numpy as np

MIN_GROUPS = 10
PROOF_FOLDS = 5
SHUFFLES = 256
BOOTSTRAPS = 2000
SEED = 20261208
WORD = re.compile(r"\w+", re.UNICODE)
WORD_OR_PUNCTUATION = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Example:
    text: str
    group: str
    label: int


def prompt_key(text):
    return "text:" + " ".join(text.casefold().split())


def read_piles(pile_a, pile_b, *, limit=600):
    examples = []
    seen = {}
    for label, pile in ((1, pile_a), (-1, pile_b)):
        for line in pile.splitlines():
            if not line.strip():
                continue
            name, tab, prompt = line.partition("\t")
            text = (prompt if tab else name).strip()
            if not text or (tab and not name.strip()):
                raise ValueError("Each line needs a prompt and any problem name must come before a tab.")
            key = prompt_key(text)
            group = "named:" + name.strip() if tab else key
            if seen.setdefault(key, group) != group:
                raise ValueError("Use the same problem name on every copy of a repeated prompt.")
            examples.append(Example(text, group, label))
    if limit is not None and len(examples) > limit:
        raise ValueError(f"Use up to {limit} prompts in one comparison.")
    if len({example.label for example in examples}) != 2:
        raise ValueError("Enter at least one prompt in each pile.")
    return examples


def group_rows(groups):
    rows = defaultdict(list)
    for index, group in enumerate(groups):
        rows[group].append(index)
    return [np.asarray(indices) for indices in rows.values()]


def stable_order(groups, salt):
    return sorted(set(groups), key=lambda group: hashlib.sha256(f"{SEED}/{salt}/{group}".encode()).digest())


def counts(labels, groups):
    return {
        "a": {"lines": int(np.sum(labels == 1)), "groups": len(set(groups[labels == 1]))},
        "b": {"lines": int(np.sum(labels == -1)), "groups": len(set(groups[labels == -1]))},
        "lines": len(labels),
        "groups": len(set(groups)),
    }


def surface(examples, label):
    texts = [example.text for example in examples if example.label == label]
    return {
        "questions": sum(text.endswith("?") for text in texts) / len(texts) if texts else None,
        "medianWords": float(np.median([len(WORD.findall(text)) for text in texts])) if texts else None,
    }


class Comparison:
    def __init__(self, examples, *, cross_validated=False):
        self.examples = examples
        self.labels = np.asarray([example.label for example in examples])
        self.groups = np.asarray([example.group for example in examples])
        ordered = stable_order(self.groups, "split")
        self.held_out = np.isin(self.groups, ordered[::2])
        self.test_folds = None
        if cross_validated:
            fold_by_group = {group: i % PROOF_FOLDS for i, group in enumerate(stable_order(self.groups, "proof"))}
            self.test_folds = np.asarray([fold_by_group[group] for group in self.groups])
        self.paired = bool(set(self.groups[self.labels == 1]) & set(self.groups[self.labels == -1]))

    def subsets(self, query="", scope="both"):
        if scope not in ("both", "a", "b"):
            raise ValueError("Choose both piles, pile A, or pile B.")
        if not query.strip():
            return {"all": np.arange(len(self.examples))}
        needle = query.strip().casefold()
        matches = np.asarray([needle in example.text.casefold() for example in self.examples])
        applies = np.ones(len(self.labels), dtype=bool) if scope == "both" else self.labels == (1 if scope == "a" else -1)
        return {
            "kept": np.flatnonzero(~applies | matches),
            "dropped": np.flatnonzero(~applies | ~matches),
        }

    def describe(self, rows):
        training = rows if self.test_folds is not None else rows[~self.held_out[rows]]
        test = rows if self.test_folds is not None else rows[self.held_out[rows]]
        examples = [self.examples[i] for i in training]
        rng = np.random.default_rng(SEED)
        examples_by_pile = {}
        for key, label in (("a", 1), ("b", -1)):
            pile = [example.text for example in examples if example.label == label]
            examples_by_pile[key] = [pile[i] for i in rng.permutation(len(pile))[:5]]
        return {
            "counts": counts(self.labels[rows], self.groups[rows]),
            "training": counts(self.labels[training], self.groups[training]),
            "test": counts(self.labels[test], self.groups[test]),
            "examples": examples_by_pile,
            "surface": {"a": surface(examples, 1), "b": surface(examples, -1)},
        }

    def sufficient(self, rows):
        for positions in self.partitions(rows):
            split = rows[positions]
            a = set(self.groups[split][self.labels[split] == 1])
            b = set(self.groups[split][self.labels[split] == -1])
            if (len(a & b) if self.paired else min(len(a), len(b))) < MIN_GROUPS:
                return False
            if not self.paired:
                sizes = defaultdict(set)
                for indices in group_rows(self.groups[split]):
                    sizes[len(indices)].add(self.labels[split[indices[0]]])
                if not any(len(labels) == 2 for labels in sizes.values()):
                    return False
        return True

    def partitions(self, rows):
        if self.test_folds is None:
            return (~self.held_out[rows], self.held_out[rows])
        return tuple(self.test_folds[rows] == i for i in range(PROOF_FOLDS))


def permuted_labels(labels, groups, rng):
    """Preserve mixed-group label counts. Swap whole homogeneous groups of equal size."""
    draws = np.repeat(labels[None, :], SHUFFLES + 1, axis=0)
    homogeneous = defaultdict(list)
    for indices in group_rows(groups):
        block = labels[indices]
        if np.all(block == block[0]):
            homogeneous[len(indices)].append(indices)
        else:
            order = np.argsort(rng.random((SHUFFLES, len(indices))), axis=1)
            draws[1:, indices] = block[order]
    for blocks in homogeneous.values():
        indices = np.stack(blocks)
        block_labels = labels[indices[:, 0]]
        order = np.argsort(rng.random((SHUFFLES, len(blocks))), axis=1)
        draws[1:, indices] = block_labels[order, None]
    return draws


def dual_reader(train, test):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1
    a = (train - mean) / std
    b = (test - mean) / std
    kernel = a @ a.T
    penalty = float(kernel.diagonal().mean())
    if penalty == 0:
        return np.zeros((len(test), len(train)))
    kernel.flat[::len(train) + 1] += penalty
    return np.linalg.solve(kernel, (b @ a.T).T).T


def predict(reader, labels):
    centers = labels.mean(axis=1, keepdims=True)
    return (labels - centers) @ reader.T + centers


def concordance(scores, labels):
    """Mann–Whitney wins and possible pairs, awarding half a win to ties."""
    order = np.argsort(scores, axis=1)
    ordered_scores = np.take_along_axis(scores, order, axis=1)
    positives = np.take_along_axis(labels == 1, order, axis=1)
    negatives = ~positives
    positions = np.arange(scores.shape[1])
    breaks = ordered_scores[:, 1:] != ordered_scores[:, :-1]
    starts = np.maximum.accumulate(np.where(np.column_stack((np.ones(len(scores), bool), breaks)), positions, 0), axis=1)
    ends = np.minimum.accumulate(
        np.where(np.column_stack((breaks, np.ones(len(scores), bool))), positions, scores.shape[1])[:, ::-1],
        axis=1,
    )[:, ::-1]
    cumulative = np.column_stack((np.zeros(len(scores), dtype=int), np.cumsum(negatives, axis=1)))
    left = np.take_along_axis(cumulative, starts, axis=1)
    right = np.take_along_axis(cumulative, ends + 1, axis=1)
    wins = np.sum(positives * (left + right) * .5, axis=1)
    return wins, positives.sum(axis=1) * negatives.sum(axis=1)


def score_parts(scores, labels, groups):
    parts = [concordance(scores[:, rows], labels[:, rows]) for rows in group_rows(groups) if len(rows) > 1]
    if not parts:
        return np.zeros((2, 0, len(scores)))
    return np.asarray(parts).transpose(1, 0, 2)


def ratios(wins, pairs):
    return np.divide(wins, pairs, out=np.full(np.shape(wins), .5), where=pairs > 0)


def scores_for(scores, labels, groups, paired):
    if not paired:
        return ratios(*concordance(scores, labels))
    return ratios(*score_parts(scores, labels, groups).sum(axis=1))


def group_bootstrap(predictions, labels, groups, paired, rng):
    if paired:
        wins, pairs = score_parts(predictions[None, :], labels[None, :], groups)[:, :, 0]
        usable = pairs > 0
        wins, pairs = wins[usable], pairs[usable]
        weights = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=BOOTSTRAPS)
        return ratios(weights @ wins, weights @ pairs)

    _, membership = np.unique(groups, return_inverse=True)
    size = int(membership.max()) + 1
    weights = rng.multinomial(size, np.full(size, 1 / size), size=BOOTSTRAPS)
    order = np.argsort(predictions)
    sorted_scores = predictions[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    positive = labels[order] == 1
    ordered_weights = weights[:, membership[order]]
    a = np.add.reduceat(ordered_weights * positive, starts, axis=1)
    b = np.add.reduceat(ordered_weights * ~positive, starts, axis=1)
    pairs = a.sum(axis=1) * b.sum(axis=1)
    wins = (a * (b.cumsum(axis=1) - b * .5)).sum(axis=1)
    return ratios(wins[pairs > 0], pairs[pairs > 0])


def summarize(predictions, draws, groups, paired):
    scores = scores_for(predictions, draws, groups, paired)
    samples = group_bootstrap(predictions[0], draws[0], groups, paired, np.random.default_rng(SEED))
    low, high = np.quantile(samples, [.025, .975])
    null = scores[1:]
    shuffle_sd = float(null.std())
    spread = 1.96 * shuffle_sd
    # The bootstrap uses fixed predictions. The shuffles refit and reselect the layer.
    lower = max(0., min(low, scores[0] - spread))
    upper = min(1., max(high, scores[0] + spread))
    return {
        "score": float(scores[0]), "range": [float(lower), float(upper)], "shuffleSD": shuffle_sd,
        "shuffle": float(np.median(null)), "shuffle95": float(np.quantile(null, .95)),
        "p": float((1 + np.sum(null >= scores[0])) / len(scores)),
    }


def stamp(result):
    if result is None:
        return "too few to tell"
    if result["score"] >= .60 and result["p"] <= .05:
        return "real"
    if result["range"][1] < .60:
        return "no better than chance"
    return "too few to tell"


def text_features(examples, fit):
    tokens = [Counter(WORD_OR_PUNCTUATION.findall(example.text.casefold())) for example in examples]
    vocab = {word: i for i, word in enumerate(sorted({word for row in fit for word in tokens[row]}))}
    features = np.zeros((len(examples), len(vocab)), dtype=np.float32)
    for row, bag in enumerate(tokens):
        for word, count in bag.items():
            if word in vocab:
                features[row, vocab[word]] = count
    return features


def word_predictions(comparison, training, test, train_draws):
    examples = [comparison.examples[i] for i in np.r_[training, test]]
    split = len(training)
    words = text_features(examples, range(split))
    return predict(dual_reader(words[:split], words[split:]), train_draws)


def summarize_predictions(comparison, test, predictions, test_draws):
    groups = comparison.groups[test]
    pooled = summarize(predictions, test_draws, groups, False)
    if not comparison.paired:
        return pooled
    return summarize(predictions, test_draws, groups, True) | {"pooled": pooled}


def selected_model_predictions(layers, training, test, train_draws, groups, paired, *, layer_cv=None):
    fold_groups = stable_order(groups, "folds")
    folds = [np.isin(groups, fold_groups[i::3]) for i in range(3)]
    chosen = np.zeros(len(train_draws), dtype=int)
    best = np.full(len(train_draws), -1.)
    selected_predictions = np.zeros((len(train_draws), len(test)))
    for layer, raw in sorted(layers.items()):
        fit = raw[training].reshape(len(training), -1).astype(np.float32)
        oof = np.empty(train_draws.shape)
        for validation in folds:
            reader = dual_reader(fit[~validation], fit[validation])
            oof[:, validation] = predict(reader, train_draws[:, ~validation])
        quality = scores_for(oof, train_draws, groups, paired)
        if layer_cv is not None:
            layer_cv[layer] = (float(quality[0]), float(quality[1:].std()))
        improve = quality > best
        if np.any(improve):
            if len(test):
                target = raw[test].reshape(len(test), -1).astype(np.float32)
                selected_predictions[improve] = predict(dual_reader(fit, target), train_draws[improve])
            chosen[improve] = layer
            best[improve] = quality[improve]
    return selected_predictions, int(chosen[0])


def cross_validate(comparison, rows, partitions, draws, layers):
    model = np.empty(draws.shape)
    words = np.empty(draws.shape)
    folds = []
    for held_out in partitions:
        training, test = rows[~held_out], rows[held_out]
        train_draws = draws[:, ~held_out]
        model[:, held_out], layer = selected_model_predictions(
            layers, training, test, train_draws, comparison.groups[training], comparison.paired,
        )
        words[:, held_out] = word_predictions(comparison, training, test, train_draws)
        folds.append({"layer": layer, "heldOut": counts(comparison.labels[test], comparison.groups[test])})
    return model, words, folds


def analyze(comparison, rows, layers):
    """Fit using only training rows. Each shuffle follows the same layer selection and scoring."""
    result = comparison.describe(rows)
    result.update(stamp=stamp(None), paired=comparison.paired, model=None, words=None)
    if not comparison.sufficient(rows):
        return result, {}
    if not layers:
        raise ValueError("A comparison with enough examples needs a model recording.")

    labels, groups = comparison.labels, comparison.groups
    rng = np.random.default_rng(SEED)
    partitions = comparison.partitions(rows)
    draws = np.empty((SHUFFLES + 1, len(rows)), dtype=labels.dtype)
    for partition in partitions:
        split = rows[partition]
        draws[:, partition] = permuted_labels(labels[split], groups[split], rng)
    vectors = {}
    if comparison.test_folds is not None:
        model, words, result["folds"] = cross_validate(comparison, rows, partitions, draws, layers)
        test, test_draws = rows, draws
    else:
        fit_mask, test_mask = partitions
        training, test = rows[fit_mask], rows[test_mask]
        train_draws, test_draws = draws[:, fit_mask], draws[:, test_mask]
        layer_cv = {}
        model, layer = selected_model_predictions(
            layers, training, test, train_draws, groups[training], comparison.paired, layer_cv=layer_cv,
        )
        words = word_predictions(comparison, training, test, train_draws)
        for source_layer, raw in layers.items():
            positives = raw[training[labels[training] == 1]].astype(np.float32)
            negatives = raw[training[labels[training] == -1]].astype(np.float32)
            vectors[source_layer] = positives.mean(axis=(0, 1)) - negatives.mean(axis=(0, 1))
        result["layer"] = layer
        best_score, shuffle_sd = layer_cv[layer]
        near_top = [index for index, (score, _) in layer_cv.items() if score >= best_score - 1.96 * shuffle_sd]
        thirds = {min(2, index * 3 // 40) for index in near_top}
        result["layerCvScores"] = {index: score for index, (score, _) in layer_cv.items()}
        result["bestLayerCvShuffleSD"] = shuffle_sd
        result["nearTopLayers"] = near_top
        result["regions"] = [("first", "middle", "last")[index] for index in sorted(thirds)]

    result["model"] = summarize_predictions(comparison, test, model, test_draws)
    result["words"] = summarize_predictions(comparison, test, words, test_draws)
    if comparison.paired:
        parts = score_parts(model[:1], test_draws[:1], groups[test])
        result["pairs"] = int(parts[1].sum())
        result["pairedGroups"] = int(np.sum(parts[1] > 0))
    result["stamp"] = stamp(result["model"])
    return result, vectors
