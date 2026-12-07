# 实验报告：基于 DDXPlus 的疾病诊断系统

**课程**：人工智能导论 · 第四章 知识表达　|　**实验三**
**仓库地址**：https://github.com/Peeeeeeeeeek/ddxplus-knowledge-lab
**姓名 / 学号**：（待填）

---

## 一、实验目标

阅读知识表达与推理教程，用**贝叶斯网络（变量消元）**和**手写 ID3 决策树（预剪枝）**分别实现一个疾病诊断系统，在 DDXPlus 呼吸道子集上对比两者的诊断效果，并重点观察证据缺失时的行为差异。

## 二、环境与复现

Python 3.9 以上，无第三方依赖。

```bash
cd knowledge-lab
python python-lab/run.py --case 156 --html report.html
python python-lab/run.py --case 156 --hide E_123 --html missing.html
python python-lab/run.py --case 156 --evaluate --html evaluation.html
python python-lab/tune.py --html tuning.html
```

手写版的自检：

```bash
cd handwritten
python -B python-lab/check_step.py      # 11 段逐步校验
python -B python-lab/toy_elim.py        # 2 疾病 2 证据的消元摊开
```

## 三、数据集

DDXPlus（Tchango et al., NeurIPS 2022 D&B），许可 CC BY 4.0。

- 5 种呼吸道疾病：上呼吸道感染、支气管炎、肺炎、流感、过敏性鼻窦炎
- 每种 800 条训练 + 200 条测试，训练集与测试集互不重叠
- 每条记录 = 年龄 + 性别 + 16 个二元证据（位掩码压缩）+ 疾病标签
- 关键限制：等量抽样，**类别比例不代表真实发病率**

## 四、方法

**贝叶斯网络**：结构为 Disease → 16 个证据的树形网络，参数用拉普拉斯平滑（α=1）从训练集估计；推理用变量消元，因子表示为 `(scope, table)`，四个原语是 `restrict / multiply / sum_out / 归一化`。

**决策树**：ID3，按信息增益选分裂特征，加入 `max_depth` 和 `min_leaf` 两个预剪枝闸门；缺失分支时回退到当前节点的多数类。

## 五、实验结果

![交互工作台](docs/screenshots/playground.png)

*图 1　playground 交互工作台：左侧选病例，中间是 17 节点模型与证据状态，右侧实时后验*

留出集 1000 例，默认参数（depth=4, min_leaf=8）：

| 模型 | 准确率 | 错分 | 规模 |
| --- | --- | --- | --- |
| 贝叶斯网络 | **97.8%** | 22 | 17 节点 |
| 预剪枝决策树 | 85.8% | 142 | 17 节点 / 9 叶子 / 深 4 |
| 基线（不剪枝） | 96.5% | 35 | 334 节点 / 180 叶子 / 深 18 |

![完整病例报告](docs/screenshots/report.png)

*图 2　病例 test-156：贝叶斯后验与决策树路径。真实标签上呼吸道感染，两路线结论一致*

> 页面上后验显示为 100.00% / 0.00%，是因为渲染保留两位小数。实际值：上呼吸道感染 0.9999999999，流感 7.88×10⁻¹¹，其余在 10⁻¹³ 量级。

## 六、证据缺失实验

隐藏 `E_123`（COPD 史）后重新诊断，这是最能体现两种模型差异的一组对比。

![隐藏证据后的报告](docs/screenshots/missing-open.png)

*图 3　隐藏 E_123：消元记录（展开）与决策树的根节点回退*

**贝叶斯侧**：后验排序不变，但机理是「求和」而不是「忽略」。

```
消元记录：variable=E_123, input_scopes=[Disease, E_123], product_rows=10, result_scope=[Disease]
求和结果：每类权重 1.0
```

因为 `E_123` 是以疾病为父的二元节点，`P(否|d) + P(是|d) = 1`，边缘化等价于乘以 1。真正被抹掉的是它对支气管炎（`P(否|bron)=0.202`）和肺炎（`P(否|pneu)=0.267`）的惩罚：后验分别放大 4.94 倍和 3.74 倍。归一化分母从 `0.00107183` 变成 `0.00107317`。

**决策树侧**：在根节点就停住。根节点 4000 例、五类各 800 完全平票，按疾病代码序取 `bron`，置信度 0.2（= 1/5）。

**对照**：如果把「不知道」改成「填 0」，归一化分母会差 5 倍以上，尾部排序也会变——填值 ≠ 缺失。

## 七、参数选择

![参数选择](docs/screenshots/tuning.png)

*图 4　训练集划 2800/1200 选参，测试集只评一次*

| 配置 | 节点 | 深度 | 测试准确率 | 错分 |
| --- | --- | --- | --- | --- |
| depth=2 | 7 | 2 | 61.0% | 390 |
| depth=4, min_leaf=8（教程默认） | 17 | 4 | 85.8% | 142 |
| 验证集选中 depth=9, min_leaf=1 | 111 | 9 | **96.7%** | 33 |
| 不设限制 | 334 | 18 | 96.5% | 35 |

三个结论：默认参数是**欠拟合**而非过拟合；111 节点的树打平了 334 节点的树；深度超过 9 后只是长节点、准确率回落。

## 八、项目总结与心得

> 本节需要本人填写。可参考仓库里 `handwritten/PLAN.md` 末尾的三个引导问题：
> （1）哪个任务以为简单却卡了很久？（2）哪个 bug 是自己找出来的？（3）哪个数字和预想不一样、后来怎么解释的？

**项目总结**：（待填）

**心得**：（待填）

**AI 使用说明**：本项目使用了 AI 辅助。分工是：AI 负责补全 `handwritten/` 的 8 个核心函数、生成自检脚本与 HTML 报告模板；本人负责理解算法机制（变量消元、信息增益、缺失证据处理）、设计实验、解释结果并撰写本报告。

## 九、文件说明

```
knowledge-lab/          完整项目（含 playground 工作台）
  python-lab/           data / bayes / tree / run / tune
  report.html           完整病例报告
  missing.html          隐藏证据报告
  evaluation.html       测试集评估与混淆矩阵
  tuning.html           参数选择
handwritten/            手写版：11 段自检全绿
  python-lab/toy_elim.py   2 变量消元演示，可手算核对
  PLAN.md               21 个任务的分解与验收标准
docs/screenshots/       本报告用到的截图
```

## 十、声明

本项目仅用于课程教学实验，不构成医疗建议或临床决策依据。
