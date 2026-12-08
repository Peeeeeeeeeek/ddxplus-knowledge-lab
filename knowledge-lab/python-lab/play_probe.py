"""量化 playground 上的三条观察（第二版：分层更细，避免小样本）。

跑法（在 knowledge-lab 根目录）：
    python python-lab/play_probe.py
"""
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict

ALPHAS = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0)


def predict_all(net, test, binary):
    out = {}
    for row in test:
        x = {k: v for k, v in row["x"].items() if k in binary}
        post, _, _ = infer(net, "Disease", x)
        out[row["id"]] = post
    return out


def main():
    train, test, binary, labels = load_dataset()
    features = dict(binary, age="年龄段", sex="性别")
    tree = build_tree(train, features, 4, 8)

    # ---------- 观察一：平滑系数 ----------
    print("=" * 78)
    print("观察一：平滑系数 α 的影响（以 α=1 为基准）")
    print("=" * 78)
    base = predict_all(estimate_network(train, binary, labels, alpha=1.0), test, binary)
    typical_ids = [k for k, p in base.items() if p[0][1] >= 0.99]
    murky_ids = [k for k, p in base.items() if p[0][1] < 0.80]
    print(f"  基准分组：典型 {len(typical_ids)} 条（p1≥0.99），混淆 {len(murky_ids)} 条（p1<0.80）")
    print()
    print(f"  {'α':<7}{'准确率':<9}{'典型组最大变化':<16}{'混淆组最大变化':<16}{'混淆组中位变化'}")
    for alpha in ALPHAS:
        net = estimate_network(train, binary, labels, alpha=alpha)
        post = predict_all(net, test, binary)
        acc = mean(1.0 if post[r["id"]][0][0] == r["label"] else 0.0 for r in test)
        typ, mur = [], []
        for rid, p in post.items():
            old = dict(base[rid])
            d = max(abs(v - old[k]) for k, v in p)
            if rid in typical_ids:
                typ.append(d)
            elif rid in murky_ids:
                mur.append(d)
        print(f"  {alpha:<7}{acc:<9.4f}{max(typ):<16.2e}{max(mur):<16.2e}{median(mur):.2e}")

    # ---------- 观察二：三档样例上的两模型一致度 ----------
    print()
    print("=" * 78)
    print("观察二：典型 / 非典型 / 混淆 三档上，两模型的一致程度")
    print("=" * 78)
    rows = []
    for row in test:
        post = base[row["id"]]
        p1, p2 = post[0][1], post[1][1]
        t = predict(tree, row["x"])
        rows.append({
            "gold": row["label"], "bn": post[0][0], "p1": p1, "p2": p2,
            "margin": p1 - p2, "tree": t["label"], "conf": t["confidence"],
            "top2": [post[0][0], post[1][0]],
        })

    def bucket(r):
        if r["p1"] >= 0.99:
            return "典型"
        if r["p1"] >= 0.80:
            return "非典型"
        return "混淆"

    groups = {"典型": [], "非典型": [], "混淆": []}
    for r in rows:
        groups[bucket(r)].append(r)

    print(f"  {'组':<6}{'n':<6}{'树=贝叶斯Top1':<15}{'树∈贝叶斯Top2':<15}"
          f"{'平均p1':<10}{'平均间距':<10}{'树准确率'}")
    for name in ("典型", "非典型", "混淆"):
        g = groups[name]
        if not g:
            continue
        agree = mean(1.0 if r["bn"] == r["tree"] else 0.0 for r in g)
        top2 = mean(1.0 if r["tree"] in r["top2"] else 0.0 for r in g)
        tacc = mean(1.0 if r["tree"] == r["gold"] else 0.0 for r in g)
        print(f"  {name:<6}{len(g):<6}{agree:<15.1%}{top2:<15.1%}"
              f"{mean(r['p1'] for r in g):<10.4f}{mean(r['margin'] for r in g):<10.4f}{tacc:.1%}")

    # ---------- 观察三：错误结构 ----------
    print()
    print("=" * 78)
    print("观察三：树判错、贝叶斯判对的病例，按贝叶斯的把握程度分层")
    print("=" * 78)
    err = [r for r in rows if r["tree"] != r["gold"] and r["bn"] == r["gold"]]
    print(f"  共 {len(err)} 条")
    print(f"  {'贝叶斯 p1 区间':<18}{'n':<6}{'树=Top2':<12}{'平均p2':<10}{'平均间距':<10}{'树置信度'}")
    for lo, hi, name in ((0.99, 1.01, "p1≥0.99"), (0.80, 0.99, "0.80≤p1<0.99"), (0.0, 0.80, "p1<0.80")):
        seg = [r for r in err if lo <= r["p1"] < hi]
        if not seg:
            continue
        s2 = [r for r in seg if r["tree"] == r["top2"][1]]
        print(f"  {name:<18}{len(seg):<6}{len(s2) / len(seg):<12.1%}"
              f"{mean(r['p2'] for r in seg):<10.4f}{mean(r['margin'] for r in seg):<10.4f}"
              f"{mean(r['conf'] for r in seg):.2f}")
    s2 = [r for r in err if r["tree"] == r["top2"][1]]
    print(f"  合计：树给出的是贝叶斯第二答案 {len(s2)}/{len(err)} = {len(s2) / len(err):.1%}")

    print()
    print("=" * 78)
    print("附：混淆组里两模型结论不同的前 6 条")
    print("=" * 78)
    diff = [r for r in groups["混淆"] if r["bn"] != r["tree"]]
    print(f"  混淆组共 {len(groups['混淆'])} 条，其中两模型不同 {len(diff)} 条")
    for r in diff[:6]:
        print(f"  真值 {r['gold']:<5} | 贝叶斯 {r['bn']}({r['p1']:.3f}) vs "
              f"树 {r['tree']}({r['conf']:.2f}) | 次高 {r['top2'][1]}({r['p2']:.3f})")


if __name__ == "__main__":
    main()
