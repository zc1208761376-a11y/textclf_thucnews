import json

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from config import PROCESSED_DIR, REPORTS_DIR, ARTIFACTS_DIR, BERT_DIR, TEXT_COL, LABEL_COL


MODEL_NAME = "bert-base-chinese"
MAX_LENGTH = 128


def load_jsonl(path):
    return pd.read_json(path, lines=True)


def build_label_mapping(train_df):
    labels = sorted(train_df[LABEL_COL].unique().tolist())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    return label2id, id2label


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    BERT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_jsonl(PROCESSED_DIR / "train.jsonl")
    dev_df = load_jsonl(PROCESSED_DIR / "dev.jsonl")

    label2id, id2label = build_label_mapping(train_df)

    with open(ARTIFACTS_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {"label2id": label2id, "id2label": id2label},
            f,
            ensure_ascii=False,
            indent=2,
        )

    train_df = train_df.copy()
    dev_df = dev_df.copy()

    train_df["label_id"] = train_df[LABEL_COL].map(label2id)
    dev_df["label_id"] = dev_df[LABEL_COL].map(label2id)

    train_ds = Dataset.from_pandas(train_df[[TEXT_COL, "label_id"]])
    dev_ds = Dataset.from_pandas(dev_df[[TEXT_COL, "label_id"]])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess(examples):
        return tokenizer(
            examples[TEXT_COL],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    train_ds = train_ds.map(preprocess, batched=True)
    dev_ds = dev_ds.map(preprocess, batched=True)

    train_ds = train_ds.rename_column("label_id", "labels")
    dev_ds = dev_ds.rename_column("label_id", "labels")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
            "weighted_f1": f1_score(labels, preds, average="weighted"),
        }

    args = TrainingArguments(
        output_dir=str(ARTIFACTS_DIR / "bert_checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        learning_rate=2e-5,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=64,
        num_train_epochs=5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()

    trainer.save_model(str(BERT_DIR))
    tokenizer.save_pretrained(str(BERT_DIR))

    with open(REPORTS_DIR / "bert_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("BERT 微调完成。")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()