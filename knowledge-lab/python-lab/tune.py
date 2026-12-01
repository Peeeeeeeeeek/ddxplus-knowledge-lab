"""用训练集另划验证集选树参数，最终指标只在留出测试集上报告。

    python python-lab/tune.py
    python python-lab/tune.py --html tuning.html

划分逻辑：4000 条训练集打乱后取 2800 训练 / 1200 验证，
1000 条测试集全程不参与选参，只在最后评一次。
"""
import argparse
import random
from pathlib import Path

from data import load_dataset
from tree import build_tree, predict, tree_size

GRID_DEPTH = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
GRID_LEAF = [1, 2, 4, 8, 16, 32]
SEED = 20261201
VAL_RATIO = 0.3


def accuracy(rows, tree):
    hits = sum(1 for row in rows if predict(tree, row["x"])["label"] == row["label"])
    return hits / len(rows)


def split_validation(rows, seed=SEED, ratio=VAL_RATIO):
    """打乱后切出验证集，返回 (训练部分, 验证部分)。"""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - ratio))
    return shuffled[:cut], shuffled[cut:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="把三张表写成 HTML")
    args = parser.parse_args()

    train, test, binary, labels = load_dataset()
    features = dict(binary, age="年龄段", sex="性别")
    part_train, part_val = split_validation(train)
    print(f"训练 {len(part_train)} / 验证 {len(part_val)} / 留出测试 {len(test)}\n")

    # 网格：每个组合都在同一份 2800 上建树，只在 1200 上打分。
    grid = []
    for depth in GRID_DEPTH:
        for leaf in GRID_LEAF:
            tree = build_tree(part_train, features, depth, leaf)
            size = tree_size(tree)
            grid.append({
                "depth": depth, "leaf": leaf, "size": size,
                "val": accuracy(part_val, tree),
            })

    # 选出验证集最好的一组；同分时取更小的树，再同则取更浅的。
    best = max(grid, key=lambda row: (row["val"], -row["size"]["nodes"], -row["depth"]))
    print(f"验证集选中 depth={best['depth']}，min_leaf={best['leaf']}"
          f"（验证准确率 {best['val']:.4f}，{best['size']['nodes']} 节点）\n")

    # 确定参数后用全部 4000 条重训，再在留出测试集上报告最终指标。
    def final(depth, leaf):
        tree = build_tree(train, features, depth, leaf)
        acc = accuracy(test, tree)
        return {"accuracy": acc, "wrong": round((1 - acc) * len(test)), "size": tree_size(tree)}

    picked = final(best["depth"], best["leaf"])
    references = {
        "depth=2（教程练习）": final(2, 8),
        "depth=4, min_leaf=8（默认）": final(4, 8),
        "不设限制（基线）": final(None, 1),
    }

    # 表一：固定 min_leaf=8，逐层加深。
    lines = ["| depth | 节点 | 叶子 | 深度 | 验证准确率 | 测试准确率 | 错分 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in grid:
        if row["leaf"] != 8:
            continue
        acc = accuracy(test, build_tree(train, features, row["depth"], 8))
        lines.append(
            f"| {row['depth']} | {row['size']['nodes']} | {row['size']['leaves']} | "
            f"{row['size']['depth']} | {row['val']:.4f} | {acc:.4f} | {round((1 - acc) * len(test))} |"
        )

    # 表二：验证集前 8 名。
    lines += ["", "| depth | min_leaf | 节点 | 叶子 | 深度 | 验证准确率 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in sorted(grid, key=lambda r: (-r["val"], r["size"]["nodes"]))[:8]:
        lines.append(
            f"| {row['depth']} | {row['leaf']} | {row['size']['nodes']} | "
            f"{row['size']['leaves']} | {row['size']['depth']} | {row['val']:.4f} |"
        )

    # 表三：选中参数与对照，测试集上的最终指标。
    lines += ["", "| 配置 | 节点 | 叶子 | 深度 | 测试准确率 | 错分 |",
              "| --- | --- | --- | --- | --- | --- |"]
    table3 = [(f"选中 depth={best['depth']}, min_leaf={best['leaf']}", picked)]
    table3 += list(references.items())
    for name, res in table3:
        lines.append(
            f"| {name} | {res['size']['nodes']} | {res['size']['leaves']} | "
            f"{res['size']['depth']} | {res['accuracy']:.4f} | {res['wrong']} |"
        )

    report = "\n".join(lines)
    print(report)

    if args.html:
        body = report.replace("\n\n", "\n").splitlines()
        rows = "\n".join(
            f"<p>{line}</p>" if not line.startswith("|") else "" for line in body
        )
        tables = []
        block = []
        for line in report.splitlines() + [""]:
            if line.startswith("|"):
                block.append(line)
            elif block:
                tables.append(_table(block))
                block = []
        args.html.write_text(_page(tables, best, picked), encoding="utf-8")
        print(f"\n已写出 {args.html}")


def _table(block):
    """把 markdown 表格块转成 HTML 表。"""
    head, body = block[0], block[2:]
    cells = lambda line: [cell.strip() for cell in line.strip("|").split("|")]
    thead = "".join(f"<th>{cell}</th>" for cell in cells(head))
    tbody = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells(line)) + "</tr>" for line in body
    )
    return f"<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table>"


def _page(tables, best, picked):
    body = "\n".join(f"<section>{table}</section>" for table in tables)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>决策树参数选择</title>
<style>
body{{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:760px;margin:40px auto;
padding:0 20px;color:#222;line-height:1.7}}
h1{{font-size:22px;font-weight:500}}
table{{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px}}
th,td{{border:1px solid #ddd;padding:6px 10px;text-align:center}}
th{{background:#f6f6f4;font-weight:500}}
section{{margin-bottom:28px}}
.note{{color:#666;font-size:13px}}
</style></head><body>
<h1>决策树参数选择：训练集划验证集，测试集只评一次</h1>
<p class="note">4000 条训练集打乱后划 2800 / 1200；1000 条留出测试集全程不参与选参。
选中 depth={best["depth"]}、min_leaf={best["leaf"]}，最终测试准确率 {picked["accuracy"]:.4f}。</p>
{body}
<p class="note">仅用于教学实验，不构成医疗建议或临床决策依据。</p>
</body></html>"""


if __name__ == "__main__":
    main()
