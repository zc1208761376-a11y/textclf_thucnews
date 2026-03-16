import argparse
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import BERT_DIR


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    return tokenizer, model


def predict_text(text: str):
    tokenizer, model = load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred_id = int(torch.argmax(probs).item())

    pred_label = model.config.id2label[pred_id]
    prob_map = {
        model.config.id2label[i]: float(probs[i].item())
        for i in range(len(probs))
    }
    return pred_label, prob_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True)
    args = parser.parse_args()

    pred_label, prob_map = predict_text(args.text)
    print("预测标签:", pred_label)
    print("概率分布:", prob_map)


if __name__ == "__main__":
    main()