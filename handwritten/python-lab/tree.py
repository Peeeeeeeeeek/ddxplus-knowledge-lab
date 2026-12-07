"""手写 ID3：信息增益、预剪枝、预测与规则。"""
from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    """按标签计数算信息熵，单位 bit。只遍历出现过的类，避免 log(0)。"""
    counts = Counter(row["label"] for row in rows)
    return -sum((n / len(rows)) * log2(n / len(rows)) for n in counts.values())


def score_split(rows, feature):
    """按取值分桶，返回 (信息增益, 分组)。

    增益 = 分裂前的熵 - 各子集熵按样本占比加权之和。
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    remaining = sum(len(group) / len(rows) * entropy(group) for group in groups.values())
    return entropy(rows) - remaining, dict(groups)


def build_tree(rows, features, max_depth=4, min_leaf=8):
    """递归建 ID3，深度和最小叶样本数两个闸门同时生效。"""
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度和最小叶样本数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        # 多数类；票数相同时按疾病代码排序取小的，保证结果可复现。
        label = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}

        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node

        # 只接受能切出 ≥2 个子集、且每个子集都不少于 min_leaf 条的分裂。
        best_gain, best = 1e-9, None
        for feature in available:
            gain, groups = score_split(subset, feature)
            if len(groups) > 1 and min(len(g) for g in groups.values()) >= min_leaf and gain > best_gain:
                best_gain, best = gain, (feature, groups)
        if best is None:
            return node

        feature, groups = best
        remaining = [key for key in available if key != feature]
        node.update(
            feature=feature, gain=best_gain,
            children={value: grow(group, remaining, depth + 1) for value, group in groups.items()},
        )
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    """沿树下降到叶子；缺证据或遇到没见过的取值就停在当前节点。"""
    path = []
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"], "path": path, "counts": node["counts"],
        "n": node["n"], "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(node, conditions=()):
    """每到一个叶子输出一条 IF–THEN 规则。"""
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
