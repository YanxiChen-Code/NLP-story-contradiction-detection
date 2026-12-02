import argparse
import json
from pathlib import Path

import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2


def load_trip(path, limit=None):
    examples = []
    with open(path, encoding="utf-8") as file:
        for row_number, line in enumerate(file):
            if limit is not None and row_number >= limit:
                break
            row = json.loads(line)
            if "stories" not in row:
                add_example(examples, row["id"], row["sentences"],
                            row["has_contradiction"], row["conflict_pairs"])
                continue
            stories = row["stories"]
            if len(stories) != 2 or sum(s["plausible"] for s in stories) != 1:
                raise ValueError("Expected a pair containing one plausible story.")
            for story in stories:
                has_conflict = not story["plausible"]
                raw_pairs = (story.get("confl_pairs") or row.get("confl_pairs", [])) if has_conflict else []
                add_example(examples, row["example_id"], story["sentences"],
                            has_conflict, raw_pairs)
    return examples


def add_example(examples, example_id, sentences, has_conflict, raw_pairs):
    pairs = {tuple(sorted(pair)) for pair in raw_pairs}
    if has_conflict and not pairs:
        raise ValueError("Implausible story has no conflict annotation.")
    if any(len(pair) != 2 or not 0 <= pair[0] < pair[1] < len(sentences)
           for pair in pairs):
        raise ValueError("Unexpected conflict pair indices.")
    examples.append({"id": example_id, "sentences": sentences,
                     "label": has_conflict, "pairs": pairs})


def count_repeats(examples):
    seen = set()
    repeats = 0
    for example in examples:
        key = tuple(example["sentences"])
        if key in seen:
            repeats += 1
        seen.add(key)
    return repeats


def divide(a, b):
    return a / b if b else 0.0


def evaluate(detector, examples):
    tp = fp = tn = fn = localized = 0
    errors = []
    for example in examples:
        result = detector(example["sentences"])
        predicted = result["has_contradiction"]
        gold = example["label"]
        primary = min(result["conflicting_pairs"], key=lambda p: (p[1], p[0]), default=None)
        if predicted and gold:
            tp += 1
            if primary in example["pairs"]:
                localized += 1
            else:
                errors.append(("Localization error", example, primary))
        elif predicted:
            fp += 1
            errors.append(("False positive", example, primary))
        elif gold:
            fn += 1
            errors.append(("False negative", example, primary))
        else:
            tn += 1

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    metrics = {
        "Accuracy": divide(tp + tn, len(examples)),
        "Precision": precision,
        "Recall": recall,
        "F1": divide(2 * precision * recall, precision + recall),
        "Pair accuracy": divide(localized, tp + fn),
    }
    return metrics, (tp, fp, tn, fn), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Local TRIP Cloze JSONL file")
    parser.add_argument("--limit", type=int, help="Only use the first N lines of the file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.dataset.is_file():
        parser.error("Dataset missing. Download the JSONL file from the TRIP repository first.")

    examples = load_trip(args.dataset, args.limit)
    if not examples:
        parser.error("Dataset is empty")
    print(f"Evaluating {len(examples)} story instances")
    print("Repeated story instances (exact copies of an earlier story):", count_repeats(examples))
    old, old_counts, _ = evaluate(v1.detect_contradictions, examples)
    new, new_counts, errors = evaluate(v2.detect_contradictions, examples)

    print(f"\n{'Metric':<18}{'V1':>10}{'V2':>10}")
    for name in old:
        print(f"{name:<18}{old[name]:>10.3f}{new[name]:>10.3f}")
    print(f"\nTP, FP, TN, FN (V1): {old_counts}")
    print(f"TP, FP, TN, FN (V2): {new_counts}")

    print("\nV2 error examples (zero-based pair indices):")
    for kind in ("False positive", "False negative", "Localization error"):
        matching = [error for error in errors if error[0] == kind]
        print(f"\n{kind}: {len(matching)}")
        if matching:
            _, example, primary = matching[0]
            for i, sentence in enumerate(example["sentences"]):
                print(f"  {i}: {sentence}")
            print(f"  Gold pairs: {sorted(example['pairs'])}; predicted: {primary}")


if __name__ == "__main__":
    main()
