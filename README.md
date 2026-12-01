# DDXPlus 呼吸道鉴别诊断：贝叶斯网络 vs ID3 决策树

人工智能导论 · 第四章 知识表达 · 实验三作业。

在 DDXPlus 呼吸道子集（5 种疾病、16 个二元证据 + 年龄 + 性别）上，分别用**贝叶斯网络（变量消元精确推理）**和**手写 ID3 决策树（预剪枝）**做鉴别诊断，并对比两者在证据缺失时的不同行为。

## 结果

默认参数（`--depth 4 --min-leaf 8`），留出集 1000 例：

| 模型 | 准确率 | 规模 |
| --- | --- | --- |
| 贝叶斯网络 | **97.8%** | 17 个节点，每证据一张 5×2 CPT |
| 预剪枝决策树 | **85.8%** | 17 节点 / 9 叶子 / 深度 4 |
| 基线（不剪枝） | **96.5%** | 334 节点 / 180 叶子 / 深度 18 |

预剪枝在 `min_leaf=8` 下明显欠拟合：混淆矩阵里上呼吸道感染有 34 例被判成肺炎、18 例被判成过敏性鼻窦炎，都是被深度上限卡住的分裂。

## 复现

需要 Python 3.9+，无第三方依赖。

```bash
cd knowledge-lab
python python-lab/run.py --case 156 --html report.html
python python-lab/run.py --case 156 --hide E_123 --html missing.html
python python-lab/run.py --case 156 --evaluate --html evaluation.html
```

生成的 HTML 直接用浏览器打开。`playground.html` 是可交互工作台，可以点病例、切贝叶斯/决策树、把某个症状改成"不知道"。

## 一处值得看的对比：证据缺失

病例 `test-156`（真实标签上呼吸道感染）隐藏 `E_123`（COPD 史）后：

- **贝叶斯**：后验排序不变，`urti` 仍居首。因为 `E_123` 是以疾病为父的二元节点，边缘化等价于乘 `P(否|d)+P(是|d)=1`，这条证据被无条件抹平。但 `P(无COPD|支气管炎)=0.202`、`P(无COPD|肺炎)=0.267`，所以支气管炎后验 ×4.94、肺炎 ×3.74——"不知道"真正抹掉的是对这两种病的惩罚。归一化分母从 `0.00107183` 变成 `0.00107317`。
- **决策树**：在根节点就回退。根节点 4000 例五类各 800 完全平票，按疾病代码序取 `bron`，置信度 `0.2`（= 1/5），等于随机猜。

结论：贝叶斯把"不知道"当积分，结果正确；决策树只能退回节点多数类，置信度直接失效。

## 目录

```
knowledge-lab/          课程完整项目（含 playground 工作台与三份报告）
  data/ddxplus.js       5 病 × (800 训练 + 200 测试) 的子集
  python-lab/           data.py / bayes.py / tree.py / run.py
  report.html           完整病例：后验 + 决策树路径
  missing.html          隐藏 E_123：消元过程 + 树回退
  evaluation.html       测试集：预剪枝 vs 基线
handwritten/            手写版（样板已给，核心函数在填）
  python-lab/check_step.py   分阶段自检，11 段
```

`handwritten/` 是照着课程教程从零重写核心算法的版本：`data.py`、`run.py`、`tree_size`、`rules`、`sum_out` 为已给样板，其余 8 个函数（`entropy`、`score_split`、`build_tree`、`predict`、`estimate_network`、`restrict`、`multiply`、`infer`）自己实现，用 `check_step.py` 逐段校验。

进度：

```bash
cd handwritten
python -B python-lab/check_step.py
```

## 数据来源与许可

- 数据集：[DDXPlus](https://github.com/mila-iqia/ddxplus)（Tchango et al., NeurIPS 2022 Datasets & Benchmarks），许可 CC BY 4.0。
- 子集：取 5 种呼吸道疾病（上呼吸道感染、支气管炎、肺炎、流感、过敏性鼻窦炎），每种 800 条训练 + 200 条测试，训练集与测试集互不重叠。
- 特征：16 个二元证据按位压缩成一个整数掩码，加年龄（四段分箱）与性别。
- 代码：课程包 `knowledge-lab`，Apache License 2.0，见 `LICENSE`。

## 声明

仅用于教学实验，不构成医疗建议或临床决策依据。子集经过等量抽样，类别比例不代表真实发病率。
