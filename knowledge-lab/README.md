# 知识表达与推理实验

先体验完整项目，再从零实现核心算法。两条教学路线均覆盖。

- `index.html`：实验导览、学习路线、要求与提交。
- `playground.html`：全新工作台，病例、模型图、证据三态、逐步追踪、参数控制、对照与 JSON 导出。
- `tutorial.html`：默认 Python 教程，先看数据预览，再从零实现两种算法。
- `javascript.html`：原 JavaScript 实现和交互小实验，供查阅。
- `python-lab/`：Python 标准库路线，包含变量消元、ID3、命令行与 HTML 报告。
- `project/index.html`：跟教程实现的最小可视化前端。
- `project/core.js`：浏览器 / Node 共用算法，CPT、通用离散变量消元、ID3、预剪枝、规则与评估。
- `project/app.js`：最小界面的数据流与 SVG 绘制。
- `studio.js` / `studio.css`：完整工作台界面实现。
- `data/ddxplus.js`：沿用的课程教学子集，原文件保持不变。
- `tests/test-core.cjs`：15 项算法检查，含独立枚举 oracle。
- `scripts/build_tutorial.py`：直接从真实源码提取教程代码。
- `scripts/package.py`：重建下载包与校验清单。
- `archive/`：旧版留存，不包含在新版下载包中。

## 运行

解压完整下载包，双击 `index.html` 或 `playground.html`，不需要联网、后端、API Key 或 npm 安装。

也可在本目录运行（macOS / Linux）：

```sh
python3 -m http.server 8000
```

Windows 使用 `py -m http.server 8000`。访问 http://localhost:8000/。

自动检查需 Node，无第三方依赖：

```sh
node tests/test-core.cjs
```

先重建教程，再重建包（Python 标准库即可）：

```sh
python3 scripts/build_tutorial.py
python3 scripts/build_python_tutorial.py
python3 scripts/package.py
```

## 模型与评估约定

BN：17 节点 = 1 个五值互斥疾病类别 + 16 个二值观测。它是条件独立的朴素贝叶斯结构；通用变量消元引擎没有硬编码此结构，但主模型不支持共病，风险因素箭头不表示因果。原实验建议多个疾病节点，正式 A 路线应解释简化或另建主模型。精确推理用显式因子表，复杂网络可能产生指数级中间因子。

DT：ID3；年龄固定分为 <18、18–39、40–64、65+；多路离散分裂；预剪枝要求所有子分支满足最小叶样本数。未知或未见取值回退当前节点多数类并记录。最大深度按根到叶的边数计算。叶置信度是训练频率。

全留出集评估使用完整 0/1 症状和风险因素，树额外使用年龄、性别，BN 不使用人口学特征。当前病例可编辑为未观测，属于不同观测协议，不能混为相同评估。反复调参时请单独保留验证集。

病例分型是教学筛选，不是专家临床标注。原始数据按每病等量抽样，先验不代表现实发病率，后验只在五分类子集与模型假设下成立。

## 数据来源与限制

DDXPlus：Tchango et al., NeurIPS 2022 Datasets & Benchmarks。官方项目：https://github.com/mila-iqia/ddxplus 。遵守对应下载版本的 CC-BY 协议，保留署名和引用。

本项目沿用仓库既有的 4,000 / 1,000 条压缩子集。其元数据声明来自官方 train/test 划分，但没有原始患者 ID、抽样脚本或种子，当前项目未独立核实逐条来源，不能证明患者跨划分完全去重。本地 ID 只是文件行号。相同特征组合不必然是同一患者。医学原始证据未出现不自动等于阴性；按位掩码解码为 0 是本教学文件约定。

仅用于教学，不构成任何形式的医疗建议或临床决策依据。
