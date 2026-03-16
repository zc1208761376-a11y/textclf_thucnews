import csv
import json

import joblib
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import ARTIFACTS_DIR, BERT_DIR, LABEL_COL, PROCESSED_DIR, REPORTS_DIR, TEXT_COL

BERT_BATCH_SIZE = 64
MAX_LENGTH = 128


def eval_sklearn(test_df):
    model = joblib.load(ARTIFACTS_DIR / "sklearn_pipeline.joblib")
    y_true = test_df[LABEL_COL].tolist()
    y_pred = model.predict(test_df[TEXT_COL].tolist()).tolist()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "report": classification_report(y_true, y_pred, output_dict=True),
    }
    return y_pred, metrics


def build_text_dataloader(texts, batch_size):
    return DataLoader(texts, batch_size=batch_size, shuffle=False)


def eval_bert(test_df):
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    y_true = test_df[LABEL_COL].tolist()
    y_pred = []
    texts = test_df[TEXT_COL].tolist()
    dataloader = build_text_dataloader(texts, BERT_BATCH_SIZE)

    print(f"BERT evaluation device: {device}")
    for batch_texts in tqdm(dataloader, desc="Evaluating BERT", leave=False):
        inputs = tokenizer(
            list(batch_texts),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()

        y_pred.extend(model.config.id2label[pred_id] for pred_id in pred_ids)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "report": classification_report(y_true, y_pred, output_dict=True),
    }
    return y_pred, metrics


def save_error_cases(test_df, y_pred, model_name):
    rows = []
    for _, row in test_df.iterrows():
        text = row[TEXT_COL]
        true_label = row[LABEL_COL]
        pred_label = y_pred.pop(0)
        if true_label != pred_label:
            rows.append(
                {
                    "model": model_name,
                    "text": text,
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "text_len": len(str(text)),
                }
            )

    return rows


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_json(PROCESSED_DIR / "test.jsonl", lines=True)

    sk_y_pred, sk_metrics = eval_sklearn(test_df)
    bert_y_pred, bert_metrics = eval_bert(test_df)

    summary = {
        "sklearn": sk_metrics,
        "bert": bert_metrics,
    }

    with open(REPORTS_DIR / "model_compare.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    error_rows = []
    error_rows.extend(save_error_cases(test_df, sk_y_pred.copy(), "sklearn"))
    error_rows.extend(save_error_cases(test_df, bert_y_pred.copy(), "bert"))

    with open(REPORTS_DIR / "error_analysis.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "text", "true_label", "pred_label", "text_len"],
        )
        writer.writeheader()
        writer.writerows(error_rows)

    print(
        json.dumps(
            {
                "sklearn": {
                    "accuracy": sk_metrics["accuracy"],
                    "macro_f1": sk_metrics["macro_f1"],
                    "weighted_f1": sk_metrics["weighted_f1"],
                },
                "bert": {
                    "accuracy": bert_metrics["accuracy"],
                    "macro_f1": bert_metrics["macro_f1"],
                    "weighted_f1": bert_metrics["weighted_f1"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("模型对比和错误分析文件已输出。")


if __name__ == "__main__":
    main()
