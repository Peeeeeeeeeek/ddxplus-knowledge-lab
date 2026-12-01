# 来源与署名

## 数据集

DDXPlus（Tchango, D. et al. *DDXPlus: A new dataset for automated medical diagnosis*,
NeurIPS 2022 Datasets and Benchmarks Track），许可 CC BY 4.0。

- 上游仓库：https://github.com/mila-iqia/ddxplus
- 本项目使用的 `data/ddxplus.js` 是课程提供的小规模子集：5 种呼吸道疾病，
  每种 800 条训练 / 200 条测试，16 个二元证据 + 年龄 + 性别。
- 子集由等量抽样得到，**类别比例不代表真实发病率**；原始患者 ID 与抽样种子未提供，
  因此无法验证与官方 train/test 划分的逐条对应关系。

## 代码

`knowledge-lab/` 目录下的代码与网页来自课程配套源码包，Apache License 2.0（见 `LICENSE`）。

`handwritten/` 目录下的骨架（`data.py`、`run.py` 及若干辅助函数）同样来自该源码包；
其中 8 个核心算法函数由本人重写，用于对照学习。

## 声明

本项目仅用于课程教学实验，不构成任何医疗建议或临床决策依据。
