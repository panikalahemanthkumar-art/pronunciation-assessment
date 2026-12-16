import csv
import time
from pathlib import Path
from statistics import mean

from preprocess import load_dictionary, split_dictionary
from baseline import BaselineModel
from model import PronunciationModel


def edit_distance(a, b):

    previous = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):

        current = [i]

        for j, y in enumerate(b, 1):

            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + int(x != y)
            ))

        previous = current

    return previous[-1]


def phoneme_error_rate(prediction, references):

    # Find the nearest valid pronunciation.
    distance, rate = min(
        (
            edit_distance(prediction, ref),
            edit_distance(prediction, ref) / len(ref)
        )
        for ref in references
    )

    return rate


def collect_predictions(model, dataset):

    rows = []

    for word, references in dataset.items():

        prediction, confidence = model.predict(word)

        correct = prediction in references

        per = phoneme_error_rate(
            prediction, references
        )

        rows.append({
            "word": word,
            "prediction": " ".join(prediction),
            "references": " | ".join(
                " ".join(ref) for ref in references
            ),
            "confidence": confidence,
            "correct": int(correct),
            "per": per
        })

    # Rank by confidence with deterministic tie-breaking.
    return sorted(
        rows,
        key=lambda row: (
            -row["confidence"], row["word"]
        )
    )


def calculate_metrics(rows, coverage):

    count = max(1, round(len(rows) * coverage))

    accepted = rows[:count]

    accuracy = mean(
        row["correct"] for row in accepted
    )

    per = mean(
        row["per"] for row in accepted
    )

    return {
        "coverage": coverage,
        "actual_coverage": count / len(rows),
        "word_accuracy": accuracy,
        "phoneme_error_rate": per,
        "answered": count,
        "deferred": len(rows) - count,
        "threshold": accepted[-1]["confidence"]
    }


def print_metrics(name, rows, split):

    print(f"\n{name} - {split}")

    print(
        f"{'Coverage':<12}"
        f"{'Accuracy':<12}"
        f"{'PER':<12}"
        f"{'Answered':<12}"
        f"{'Deferred':<12}"
    )

    results = []

    for coverage in [1.0, 0.75, 0.50]:

        metrics = calculate_metrics(rows, coverage)

        metrics["model"] = name
        metrics["split"] = split

        results.append(metrics)

        print(
            f"{metrics['actual_coverage']:<12.2%}"
            f"{metrics['word_accuracy']:<12.2%}"
            f"{metrics['phoneme_error_rate']:<12.2%}"
            f"{metrics['answered']:<12}"
            f"{metrics['deferred']:<12}"
        )

    return results


def save_csv(path, rows):

    if not rows:
        return

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def error_analysis(rows):

    print("\nError Analysis")

    for label, lower, upper in [
        ("Short words", 1, 5),
        ("Medium words", 6, 9),
        ("Long words", 10, float("inf"))
    ]:

        group = [
            row for row in rows
            if lower <= len(row["word"]) <= upper
        ]

        if group:

            accuracy = mean(
                row["correct"] for row in group
            )

            print(
                f"{label}: "
                f"{len(group)} words, "
                f"accuracy={accuracy:.2%}"
            )

    errors = [
        row for row in rows
        if not row["correct"]
    ]

    print("\nHigh-confidence errors:")

    for row in errors[:10]:

        print(
            row["word"],
            "| predicted:", row["prediction"],
            "| actual:", row["references"],
            "| confidence:",
            round(row["confidence"], 4)
        )


def main():

    root = Path(__file__).resolve().parents[1]

    results_dir = root / "results"

    results_dir.mkdir(exist_ok=True)

    dictionary = load_dictionary(
        root / "data" / "cmudict.dict"
    )

    train, val, test = split_dictionary(dictionary)

    all_metrics = []

    models = [
        ("baseline", BaselineModel()),
        ("main_model", PronunciationModel())
    ]

    for name, model in models:

        print(f"\nTraining {name}...")

        start = time.perf_counter()

        model.fit(train)

        print(
            "Training time:",
            round(time.perf_counter() - start, 2),
            "seconds"
        )

        print("Evaluating validation set...")

        val_rows = collect_predictions(model, val)

        all_metrics.extend(
            print_metrics(name, val_rows, "validation")
        )

        print("Evaluating test set...")

        test_rows = collect_predictions(model, test)

        all_metrics.extend(
            print_metrics(name, test_rows, "test")
        )

        save_csv(
            results_dir / f"{name}_validation.csv",
            val_rows
        )

        save_csv(
            results_dir / f"{name}_test.csv",
            test_rows
        )

        # Example operating threshold selected on validation.
        threshold = calculate_metrics(
            val_rows, 0.50
        )["threshold"]

        accepted = [
            row for row in test_rows
            if row["confidence"] >= threshold
        ]

        print("\nValidation-selected 50% threshold:")
        print("Confidence threshold:", round(threshold, 4))
        print("Actual test coverage:",
              f"{len(accepted) / len(test_rows):.2%}")

        if accepted:

            print("Accepted word accuracy:",
                  f"{mean(r['correct'] for r in accepted):.2%}")

            print("Accepted PER:",
                  f"{mean(r['per'] for r in accepted):.2%}")

        if name == "main_model":

            error_analysis(test_rows)

    save_csv(
        results_dir / "metrics.csv",
        all_metrics
    )

    print("\nEvaluation completed successfully.")

    print("Results saved in:", results_dir)


if __name__ == "__main__":

    main()
