"""三组消融实验，用来量化「顺序 / 训练集规模 / 证据缺失」对结果的影响。

    python -B python-lab/ablation.py            # 打印三张表
    python -B python-lab/ablation.py --html ablation.html

A 顺序：在课程网络与一个手工构造的链式网络上，比较不同消元顺序的结果与代价
B 训练集规模：400 → 4000 条，看两个模型各需要多少数据
C 证据缺失：随机隐藏 k 个证据，看准确率怎么掉
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict

SEED = 20261201


def chain_network():
    """手工构造 Disease → E1 → E2 → E3 的链式网络。

    课程网络是星形（证据之间不相连），任何消元顺序都等价；只有证据之间存在边时，
    顺序才会改变桶的大小。这个网络只用来比较代价，不参与诊断。
    """
    p_e1 = {"A": 0.8, "B": 0.3}
    p_e2 = {("A", 0): 0.2, ("A", 1): 0.7, ("B", 0): 0.6, ("B", 1): 0.9}
    p_e3 = {("A", 0): 0.1, ("A", 1): 0.5, ("B", 0): 0.4, ("B", 1): 0.8}

    network = {
        "Disease": {"parents": (), "domain": ("A", "B"), "cpt": {("A",): 0.6, ("B",): 0.4}},
    }
    for name, parents, table in [("E1", ("Disease",), p_e1), ("E2", ("Disease", "E1"), p_e2),
                                 ("E3", ("Disease", "E2"), p_e3)]:
        cpt = {}
        if len(parents) == 1:
            for d in ("A", "B"):
                cpt[(d, 0)], cpt[(d, 1)] = 1 - table[d], table[d]
        else:
            for d in ("A", "B"):
                for prev in (0, 1):
                    p = table[(d, prev)]
                    cpt[(d, prev, 0)], cpt[(d, prev, 1)] = 1 - p, p
        network[name] = {"parents": parents, "domain": (0, 1), "cpt": cpt}
    return network


def section_order(train, binary, labels):
    print("A. 消元顺序：结果是否相同，代价是否相同\n")
    network = estimate_network(train, binary, labels)
    evidence = {"E_201": 1, "E_66": 1, "E_94": 1}          # 三个证据已知，其余是隐藏变量
    baseline, base_z, _ = infer(network, "Disease", evidence)
    orders = [
        ["E_77", "E_181", "E_50", "E_144", "E_161", "E_88", "E_219", "E_214",
         "E_79", "E_123", "E_222", "E_41", "E_97"],
    ]
    shuffled = list(orders[0])
    for seed in (7, 42, 2026):
        random.Random(seed).shuffle(shuffled)
        orders.append(list(shuffled))

    print("课程网络（星形，证据之间没有边）")
    for index, order in enumerate(orders, 1):
        posterior, z, trace = infer(network, "Disease", evidence, order=order)
        delta = max(abs(a[1] - b[1]) for a, b in zip(posterior, baseline))
        rows = [step["product_rows"] for step in trace]
        print(f"  顺序 {index}：后验最大差异 {delta:.2e}，Z 相同 {abs(z - base_z) < 1e-18}，"
              f"每步乘积行数 {set(rows)}")

    print("\n手工链式网络 Disease → E1 → E2 → E3（证据之间有边）")
    chain = chain_network()
    for order in (["E1", "E2", "E3"], ["E2", "E1", "E3"], ["E3", "E2", "E1"]):
        posterior, _, trace = infer(chain, "Disease", {}, order=order)
        rows = [step["product_rows"] for step in trace]
        print(f"  顺序 {order}：后验 {[(d, round(p, 6)) for d, p in posterior]}，"
              f"每步乘积行数 {rows}，峰值 {max(rows)}")


def section_train_size(train, test, binary, labels):
    print("\nB. 训练集规模的影响\n")
    features = dict(binary, age="年龄段", sex="性别")
    print("| 训练条数 | 贝叶斯准确率 | 决策树准确率 | 树规模 |")
    print("| --- | --- | --- | --- |")
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    for size in (100, 200, 400, 800, 1600, 3200, 4000):
        subset = [train[i] for i in order[:size]]
        network = estimate_network(subset, binary, labels)
        tree = build_tree(subset, features, 4, 8)
        bn = sum(1 for row in test
                 if infer(network, "Disease", {k: row["x"][k] for k in binary})[0][0][0] == row["label"]) / len(test)
        tt = sum(1 for row in test if predict(tree, row["x"])["label"] == row["label"]) / len(test)
        print(f"| {size} | {bn:.4f} | {tt:.4f} | {tree['n']} 例根节点 |")


def section_missing(train, test, binary, labels):
    print("\nC. 随机隐藏 k 个证据\n")
    network = estimate_network(train, binary, labels)
    features = dict(binary, age="年龄段", sex="性别")
    tree = build_tree(train, features, 4, 8)
    keys = list(binary)
    print("| 隐藏证据数 | 贝叶斯准确率 | 决策树准确率 | 树回退比例 |")
    print("| --- | --- | --- | --- |")
    for k in (0, 1, 2, 3, 4, 6, 8):
        rng = random.Random(SEED + k)
        bn_hit = tt_hit = falls = 0
        for row in test:
            drop = set(rng.sample(keys, k))
            evidence = {key: row["x"][key] for key in keys if key not in drop}
            bn_hit += infer(network, "Disease", evidence)[0][0][0] == row["label"]
            result = predict(tree, {key: value for key, value in row["x"].items() if key not in drop})
            tt_hit += result["label"] == row["label"]
            falls += result["fallback"]
        print(f"| {k} | {bn_hit / len(test):.4f} | {tt_hit / len(test):.4f} | {falls / len(test):.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    train, test, binary, labels = load_dataset()
    section_order(train, binary, labels)
    section_train_size(train, test, binary, labels)
    section_missing(train, test, binary, labels)
