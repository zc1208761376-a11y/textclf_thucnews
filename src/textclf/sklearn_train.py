import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from config import PROCESSED_DIR, REPORTS_DIR, ARTIFACTS_DIR, TEXT_COL, LABEL_COL


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_json(PROCESSED_DIR / "train.jsonl", lines=True)
    dev_df = pd.read_json(PROCESSED_DIR / "dev.jsonl", lines=True)

    X_train = train_df[TEXT_COL].astype(str)
    y_train = train_df[LABEL_COL].astype(str)

    X_dev = dev_df[TEXT_COL].astype(str)
    y_dev = dev_df[LABEL_COL].astype(str)

    pipeline = Pipeline([
        (
            "TFIDF",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                n_jobs=-1,
                class_weight="balanced",
            )
        )
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_dev)

    metrics = {
        "accuracy": accuracy_score(y_dev, y_pred),
        "macro_f1": f1_score(y_dev, y_pred, average="macro"),
        "weighted_f1": f1_score(y_dev, y_pred, average="weighted"),
        "classification_report": classification_report(y_dev, y_pred, output_dict=True),
    }

    with open(REPORTS_DIR / "sklearn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    joblib.dump(pipeline, ARTIFACTS_DIR / "sklearn_pipeline.joblib")

    print(json.dumps({
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
    }, ensure_ascii=False, indent=2))
    print("baseline 模型训练完成。")


if __name__ == "__main__":
    main()