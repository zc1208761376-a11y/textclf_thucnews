````md
# 基于 THUCNews 的中文新闻文本分类系统

一个面向中文新闻分类任务的完整 NLP 项目，基于 THUCNews 10 类子集，覆盖从数据清洗、EDA、传统机器学习 baseline，到 BERT 微调、错误分析与 FastAPI 推理接口部署的完整闭环。

---

## 1. 项目简介

本项目以中文新闻分类为任务，使用 THUCNews 10 类子集构建一个完整的文本分类系统。  
项目重点不只是“训练出一个模型”，而是展示从原始数据处理到模型部署的完整工程流程。

支持的类别包括：

- 体育
- 财经
- 房产
- 家居
- 教育
- 科技
- 时尚
- 时政
- 游戏
- 娱乐

---

## 2. 项目亮点

- 完整的数据处理流程：原始 txt → 清洗 → 标准化 csv/jsonl
- 探索性数据分析（EDA）：类别分布、文本长度分布、高频词统计
- 传统机器学习 baseline：TF-IDF + LogisticRegression
- 深度学习方案：BERT 中文分类微调
- 多指标评估：Accuracy、Macro F1、Weighted F1
- 错分样本导出与误差分析
- FastAPI 推理接口，支持在线预测
- 项目结构清晰，便于扩展和部署

---

## 3. 数据集说明

本项目使用 **THUCNews 10 类子集**，常见数据文件为：

- `cnews.train.txt`
- `cnews.val.txt`
- `cnews.test.txt`

原始格式为每行一条样本：

```text
标签\t文本
````

例如：

```text
体育\t中国队晋级世界杯四强
科技\t苹果发布新一代芯片
```

项目会将其清洗并统一转换为：

* CSV 格式：`text,label`
* JSONL 格式：`{"text": "...", "label": "..."}`

---

## 4. 项目结构

```text
textclf_thucnews/
├─ data/
│  ├─ raw/
│  │  ├─ cnews.train.txt
│  │  ├─ cnews.val.txt
│  │  └─ cnews.test.txt
│  ├─ processed/
│  │  ├─ train_clean.csv
│  │  ├─ dev_clean.csv
│  │  ├─ test_clean.csv
│  │  ├─ train.jsonl
│  │  ├─ dev.jsonl
│  │  └─ test.jsonl
│  └─ sample/
│     └─ sample.jsonl
├─ reports/
│  ├─ eda_summary.md
│  ├─ eda_stats.json
│  ├─ sklearn_metrics.json
│  ├─ bert_metrics.json
│  ├─ model_compare.json
│  └─ error_analysis.csv
├─ artifacts/
│  ├─ sklearn_pipeline.joblib
│  ├─ label_mapping.json
│  └─ bert/
│     └─ best/
├─ src/
│  └─ textclf/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ data_clean.py
│     ├─ eda.py
│     ├─ sklearn_train.py
│     ├─ sklearn_predict.py
│     ├─ bert_train.py
│     ├─ bert_predict.py
│     ├─ error_analysis.py
│     └─ api.py
├─ requirements.txt
└─ README.md
```

---

## 5. 环境安装

建议使用 `conda` 或 `venv` 创建独立环境。

### 5.1 创建环境

```bash
conda create -n thucnews_cls python=3.10 -y
conda activate thucnews_cls
```

### 5.2 安装依赖

```bash
pip install -r requirements.txt
```

`requirements.txt` 参考如下：

```txt
pandas
numpy
scikit-learn
matplotlib
jieba
joblib
tqdm
fastapi
uvicorn
pydantic
transformers
datasets
evaluate
accelerate
torch
```

---

## 6. 数据准备

将数据文件放入：

```text
data/raw/
├─ cnews.train.txt
├─ cnews.val.txt
└─ cnews.test.txt
```

注意：

* 文件名必须与代码一致
* 文件需直接位于 `data/raw/` 下
* 每行格式必须为：`标签\t文本`

---

## 7. 数据清洗

运行以下命令，将原始 txt 文件转换为标准化的 csv/jsonl 文件：

```bash
python -m src.textclf.data_clean
```

输出文件位于：

* `data/processed/train_clean.csv`
* `data/processed/dev_clean.csv`
* `data/processed/test_clean.csv`
* `data/processed/train.jsonl`
* `data/processed/dev.jsonl`
* `data/processed/test.jsonl`

### 清洗内容包括

* 去空行
* 去非法样本
* 去重
* 文本空白规范化
* 标签合法性校验

---

## 8. EDA（探索性数据分析）

运行：

```bash
python -m src.textclf.eda
```

输出内容位于 `reports/`：

* `eda_summary.md`
* `eda_stats.json`
* `label_distribution.png`
* `text_length_distribution.png`

主要分析内容包括：

* 类别分布
* 文本长度统计
* 高频词统计
* 各类别样例展示

---

## 9. Baseline：TF-IDF + LogisticRegression

运行：

```bash
python -m src.textclf.sklearn_train
```

该步骤会：

* 使用字级别 TF-IDF 提取文本特征
* 使用 LogisticRegression 进行 10 分类训练
* 在验证集上输出 Accuracy、Macro F1、Weighted F1
* 保存训练好的 baseline 模型

生成文件：

* `artifacts/sklearn_pipeline.joblib`
* `reports/sklearn_metrics.json`

### 为什么先做 baseline？

因为 baseline 训练快、成本低、可解释性好，可以快速验证：

* 数据是否可学
* 标签是否合理
* 简单模型能达到什么效果
* 复杂模型是否有继续提升空间

---

## 10. Baseline 预测

运行：

```bash
python -m src.textclf.sklearn_predict --text "苹果公司发布新一代手机芯片"
```

输出示例：

```text
预测标签: 科技
概率分布: {'体育': 0.01, '财经': 0.03, ..., '科技': 0.86}
```

---

## 11. BERT 微调训练

运行：

```bash
python -m src.textclf.bert_train
```

该步骤会：

* 加载中文预训练模型 `bert-base-chinese`
* 构建标签映射
* 对 THUCNews 10 类任务进行微调
* 在验证集上评估性能
* 保存最佳模型

生成文件：

* `artifacts/label_mapping.json`
* `artifacts/bert/best/`
* `reports/bert_metrics.json`

---

## 12. BERT 预测

运行：

```bash
python -m src.textclf.bert_predict --text "央行公布最新货币政策信号"
```

输出示例：

```text
预测标签: 财经
概率分布: {'财经': 0.91, '时政': 0.05, ...}
```

---

## 13. 模型评估与错误分析

运行：

```bash
python -m src.textclf.error_analysis
```

该步骤会：

* 在测试集上评估 baseline 与 BERT
* 输出模型对比结果
* 导出错分样本，便于后续人工分析

生成文件：

* `reports/model_compare.json`
* `reports/error_analysis.csv`

### 错分分析重点

可以重点从以下角度分析：

* 文本过短，语义不足
* 类别边界模糊，例如“时政”和“财经”
* 新闻标题带有歧义
* 领域词覆盖不足
* 长文本被截断导致关键信息丢失

---

## 14. 启动 FastAPI 推理接口

运行：

```bash
uvicorn src.textclf.api:app --reload
```

启动后访问：

```text
http://127.0.0.1:8000/docs
```

即可在 Swagger 页面中测试接口。

### 接口示例

#### 请求

`POST /predict`

```json
{
  "text": "中国男篮晋级亚洲杯决赛"
}
```

#### 返回

```json
{
  "label": "体育",
  "probabilities": {
    "体育": 0.93,
    "娱乐": 0.01,
    "科技": 0.01
  }
}
```

---

## 15. 完整运行顺序

建议按以下顺序执行整个项目：

```bash
python -m src.textclf.data_clean
python -m src.textclf.eda
python -m src.textclf.sklearn_train
python -m src.textclf.sklearn_predict --text "苹果公司发布新一代手机芯片"
python -m src.textclf.bert_train
python -m src.textclf.bert_predict --text "央行公布最新货币政策信号"
python -m src.textclf.error_analysis
uvicorn src.textclf.api:app --reload
```

---

## 16. 关键技术说明

### 16.1 TF-IDF 和 BERT 的区别

**TF-IDF**

* 基于词/字的统计特征
* 表示为稀疏向量
* 训练快、成本低
* 可解释性较强
* 不擅长建模深层上下文语义

**BERT**

* 基于预训练语言模型
* 能建模上下文语义
* 同一词在不同语境下有不同表示
* 效果通常更好
* 训练和部署成本更高

### 16.2 Accuracy 和 F1 的区别

* **Accuracy**：整体预测正确比例
* **F1**：综合考虑 Precision 和 Recall，更适合不平衡分类任务

在多分类场景中：

* `macro F1` 更关注各类别的平均表现
* `weighted F1` 会考虑各类别样本数权重

### 16.3 为什么线上不能直接用训练脚本

因为训练脚本与推理服务职责不同：

* 训练脚本负责训练、评估、保存模型
* 推理服务负责加载已训练好的模型并快速响应请求

直接在线上加载训练脚本会导致：

* 启动慢
* 逻辑混乱
* 资源浪费
* 不利于维护

---

