"""手写 ID3：信息增益、预剪枝、预测与规则。

需要你写的只有 4 个函数：entropy / score_split / build_tree / predict。
rules 和 tree_size 已经给好，用来生成报告和检查树规模。
"""
from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    """返回这批样本标签的信息熵，单位 bit。

    H = -Σ p·log₂(p)，p 是某个类在 rows 里的占比。
    全是同一类时应该返回 0；不要对 p=0 取 log。
    """
    raise NotImplementedError("TODO 1：按标签计数算信息熵")


def score_split(rows, feature):
    """返回 (增益, 分组)。

    分组是 dict：特征取值 -> 该取值下的样本列表。
    增益 = 分裂前的熵 - 各子集熵的加权和。
    权重是 len(子集)/len(rows)，不是简单平均——这是信息增益的定义。
    """
    raise NotImplementedError("TODO 2：先按取值分桶，再算加权熵")


def build_tree(rows, features, max_depth=4, min_leaf=8):
    """递归建树，返回根节点 dict。根节点 depth = 0。

    节点形状：{"label", "counts", "n"}，
    内部节点再加 "feature"、"gain"、"children"（dict：取值 -> 子节点）。

    停止条件（满足任一就当场作叶子）：
      1. 标签纯净，只剩一类
      2. 到达深度上限（注意是 depth >= max_depth 就停）
      3. 没有候选特征的任何一个取值能把样本切成 ≥2 个子集，
         或者切出来的某个子集样本数 < min_leaf（这是预剪枝的闸门）
      4. 最佳增益 ≤ 0，用 1e-9 当阈值挡浮点噪声

    label 取多数类；票数相同时按疾病代码排序取小的（保证可复现）。
    特征在当前路径用过之后，要从候选集里去掉再递归。
    """
    raise NotImplementedError("TODO 3：写 grow 递归，套上深度和 min_leaf 两个闸门")


def predict(node, evidence):
    """沿树走到叶子，返回 {"label","path","counts","n","confidence","fallback"}。

    path 的每一项是 {"feature","value","fallback"}，按走过的顺序追加。
    以下两种情况要回退：证据里没有这个特征（取到 None）、
    或者训练时没见过这个取值（children 里没有这个键）。
    回退时把这一层记进 path（fallback=True），然后停住，
    用当前节点的 label 当答案，别再往下走。
    confidence = 该节点多数类计数 / 该节点样本数。
    """
    raise NotImplementedError("TODO 4：while 'children' in node 往下走，缺分支就回退")


def rules(node, conditions=()):
    """每到一个叶子输出一条 IF–THEN 规则，条件用元组串起来。"""
    if "children" not in node:
        return [{
            "conditions": conditions, "label": node["label"], "n": node["n"],
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    """统计树的规模：节点数、叶子数、最大深度。"""
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }
