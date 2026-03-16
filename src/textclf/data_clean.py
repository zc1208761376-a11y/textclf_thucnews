import json
import re
from pathlib import Path

import pandas as pd

from config import (
    RAW_DIR,
    PROCESSED_DIR,
    TEXT_COL,
    LABEL_COL,
    THUCNEWS_LABELS,
)


def normalize_text(text: str) -> str:
    """对原始文本做基础清洗。"""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\u3000", " ")
    return text


def is_valid_record(label: str, text: str) -> bool:
    """判断单条样本是否合法。"""
    if not label or not text:
        return False
    if label not in THUCNEWS_LABELS:
        return False
    if len(text.strip()) < 2:
        return False
    return True


def read_thucnews_txt(path: Path) -> pd.DataFrame:
    """
    读取 THUCNews 格式文本文件。
    每一行的格式为: label \\t text
    """
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            # 跳过空行，避免产生无效样本。
            line = line.strip()
            if not line:
                continue

            # 只按第一个制表符切分，防止正文里也包含制表符。
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                continue

            label, text = parts
            label = str(label).strip()
            # 对文本做统一清洗，减少后续重复处理。
            text = normalize_text(text)

            # 只保留标签合法、文本有效的样本。
            if not is_valid_record(label, text):
                continue

            records.append({
                LABEL_COL: label,
                TEXT_COL: text,
            })

    df = pd.DataFrame(records)
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """对数据表做统一清洗，包括去空、去重和格式标准化。"""
    df = df.copy()

    # 删除文本列或标签列为空值的记录。
    df = df.dropna(subset=[TEXT_COL, LABEL_COL])

    # 去重：文本和标签都相同的重复样本只保留一条。
    df = df.drop_duplicates(subset=[TEXT_COL, LABEL_COL])

    # 统一清洗文本内容，并清理标签两端空白。
    df[TEXT_COL] = df[TEXT_COL].astype(str).map(normalize_text)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()

    # 过滤清洗后仍为空字符串的记录。
    df = df[df[TEXT_COL] != ""]
    df = df[df[LABEL_COL] != ""]

    # 重建连续索引，便于后续保存和处理。
    df = df.reset_index(drop=True)
    return df


def save_jsonl(df: pd.DataFrame, output_path: Path):
    """将清洗后的数据表按 JSONL 格式保存到磁盘。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            record = {
                TEXT_COL: row[TEXT_COL],
                LABEL_COL: row[LABEL_COL],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_one_file(input_name: str, output_prefix: str):
    """处理单个原始数据文件，并同时导出 CSV 与 JSONL。"""
    input_path = RAW_DIR / input_name

    df = read_thucnews_txt(input_path)
    print(f"{input_name} 读取后样本数: {len(df)}")

    df = clean_dataframe(df)
    print(f"{input_name} 清洗后样本数: {len(df)}")

    csv_path = PROCESSED_DIR / f"{output_prefix}_clean.csv"
    jsonl_path = PROCESSED_DIR / f"{output_prefix}.jsonl"

    # 确保输出目录存在，再分别保存两种常用格式。
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    save_jsonl(df, jsonl_path)

    print(f"已保存: {csv_path}")
    print(f"已保存: {jsonl_path}")
    print("-" * 50)


def main():
    """按训练集、验证集、测试集的顺序批量处理数据。"""
    process_one_file("cnews.train.txt", "train")
    process_one_file("cnews.val.txt", "dev")
    process_one_file("cnews.test.txt", "test")


if __name__ == "__main__":
    main()
