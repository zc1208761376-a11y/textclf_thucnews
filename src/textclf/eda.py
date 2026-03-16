import json
from collections import Counter, defaultdict

import jieba
import matplotlib.pyplot as plt
import pandas as pd

from config import PROCESSED_DIR, REPORTS_DIR, TEXT_COL, LABEL_COL


STOPWORDS = {
    "的", "了", "是", "在", "和", "也", "就", "都", "而", "及", "与",
    "着", "或", "一个", "没有", "我们", "你们", "他们", "她们", "是否",
    "进行", "已经", "可以", "因为", "所以", "如果", "这个", "那个"
}


def tokenize_zh(text: str):
    return [w.strip() for w in jieba.lcut(text) if w.strip()]


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train_clean.csv")

    # 长度统计
    train_df["char_len"] = train_df[TEXT_COL].astype(str).map(len)

    # 类别分布
    label_counts = train_df[LABEL_COL].value_counts().to_dict()

    # 高频词
    counter = Counter()
    class_examples = defaultdict(list)

    for _, row in train_df.iterrows():
        label = row[LABEL_COL]
        text = str(row[TEXT_COL])

        if len(class_examples[label]) < 3:
            class_examples[label].append(text[:80])

        words = tokenize_zh(text)
        words = [w for w in words if w not in STOPWORDS and len(w) > 1]
        counter.update(words)

    top_words = counter.most_common(30)

    stats = {
        "num_samples": int(len(train_df)),
        "num_classes": int(train_df[LABEL_COL].nunique()),
        "label_distribution": label_counts,
        "char_len_mean": float(train_df["char_len"].mean()),
        "char_len_median": float(train_df["char_len"].median()),
        "char_len_p95": float(train_df["char_len"].quantile(0.95)),
        "char_len_max": int(train_df["char_len"].max()),
        "top_words": top_words,
        "class_examples": dict(class_examples),
    }

    with open(REPORTS_DIR / "eda_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    with open(REPORTS_DIR / "eda_summary.md", "w", encoding="utf-8") as f:
        f.write("# THUCNews EDA 报告\n\n")
        f.write(f"- 样本数: {stats['num_samples']}\n")
        f.write(f"- 类别数: {stats['num_classes']}\n")
        f.write(f"- 平均文本长度: {stats['char_len_mean']:.2f}\n")
        f.write(f"- 中位数长度: {stats['char_len_median']:.2f}\n")
        f.write(f"- P95 长度: {stats['char_len_p95']:.2f}\n")
        f.write(f"- 最大长度: {stats['char_len_max']}\n\n")

        f.write("## 类别分布\n")
        for label, cnt in stats["label_distribution"].items():
            f.write(f"- {label}: {cnt}\n")

        f.write("\n## 高频词 Top30\n")
        for word, cnt in stats["top_words"]:
            f.write(f"- {word}: {cnt}\n")

        f.write("\n## 各类别示例\n")
        for label, examples in stats["class_examples"].items():
            f.write(f"\n### {label}\n")
            for ex in examples:
                f.write(f"- {ex}\n")

    # 图1：类别分布
    plt.figure(figsize=(10, 6))
    train_df[LABEL_COL].value_counts().plot(kind="bar")
    plt.title("THUCNews Label Distribution")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "label_distribution.png", dpi=150)
    plt.close()

    # 图2：文本长度分布
    plt.figure(figsize=(10, 6))
    train_df["char_len"].hist(bins=60)
    plt.title("THUCNews Text Length Distribution")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "text_length_distribution.png", dpi=150)
    plt.close()

    print("EDA 完成，结果已保存到 reports/ 目录。")


if __name__ == "__main__":
    main()