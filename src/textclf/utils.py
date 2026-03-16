import json

import pandas as pd

try:
    from .config import PROCESSED_DIR, SAMPLE_DIR
except ImportError:
    from config import PROCESSED_DIR, SAMPLE_DIR


def export_sample_jsonl(input_path: str, output_path: str, n: int = 100, random_state: int = 42):
    df = pd.read_json(input_path, lines=True)
    sample_df = df.sample(n=min(n, len(df)), random_state=random_state)

    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in sample_df.iterrows():
            record = row.to_dict()
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"已导出 {len(sample_df)} 条到 {output_path}")


def main():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    export_sample_jsonl(
        input_path=str(PROCESSED_DIR / "train.jsonl"),
        output_path=str(SAMPLE_DIR / "sample.jsonl"),
        n=100,
        random_state=42,
    )


if __name__ == "__main__":
    main()
