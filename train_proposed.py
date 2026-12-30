"""Evaluate the Assignment 2 model and write a Kaggle-format prediction file."""
from pathlib import Path

import pandas as pd

from src.data import load_data, make_proposed_text, make_text, split_data
from src.models import build_proposed_model, build_models
from src.utils import evaluate_model


def main():
    root = Path(__file__).resolve().parent
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    train, test = load_data(root / "data")
    training, validation = split_data(train)

    rows = []
    per_rule_frames = []
    experiments = [
        (name, model, make_text) for name, model in build_models().items()
    ]
    experiments.append(("word_char_tfidf", build_proposed_model(), make_proposed_text))
    for name, model, text_builder in experiments:
        model.fit(text_builder(training), training["rule_violation"])
        probabilities = model.predict_proba(text_builder(validation))[:, 1]
        metrics, per_rule = evaluate_model(validation, probabilities)
        rows.append({"model": name, **metrics})
        per_rule.insert(0, "model", name)
        per_rule_frames.append(per_rule)
        if name == "word_char_tfidf":
            predictions = validation[["row_id", "rule", "body", "rule_violation"]].copy()
            predictions["probability"] = probabilities
            predictions["prediction"] = (probabilities >= 0.5).astype(int)
            predictions.to_csv(output / "assignment2_validation_predictions.csv", index=False)

    pd.DataFrame(rows).to_csv(output / "assignment2_results.csv", index=False)
    pd.concat(per_rule_frames, ignore_index=True).to_csv(
        output / "assignment2_per_rule.csv", index=False
    )

    final_model = build_proposed_model()
    final_model.fit(make_proposed_text(train), train["rule_violation"])
    submission = pd.DataFrame({
        "row_id": test["row_id"],
        "rule_violation": final_model.predict_proba(make_proposed_text(test))[:, 1],
    })
    sample = pd.read_csv(root / "data" / "sample_submission.csv")
    if not submission["row_id"].equals(sample["row_id"]):
        raise ValueError("Test and sample_submission row order do not match.")
    submission.to_csv(output / "assignment2_submission.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved results and predictions under {output}")


if __name__ == "__main__":
    main()
