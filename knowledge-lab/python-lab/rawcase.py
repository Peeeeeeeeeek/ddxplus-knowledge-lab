"""从完整 DDXPlus 数据集里挑一位病人，投影到课程的 16 个二元特征，走同一套推理。

    python python-lab/rawcase.py --csv "E:/传输文件qq/ddxplus-raw/test.csv" --html rawcase.html
    python python-lab/rawcase.py --csv ... --pathology Pneumonia --min-age 65 --require E_123
    python python-lab/rawcase.py --csv ... --evaluate        # 全部五类病例上重跑评估

投影规则：原始记录里只要出现了这 16 个证据码之一就算阳性，年龄分四箱，性别取 M/F。
原始数据有 49 类疾病、223 个证据，这里只用课程子集那 16 个，所以是一次信息压缩。
"""
import argparse
import ast
import csv
from html import escape
from math import log
from pathlib import Path

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict, tree_size

PATHOLOGY = {
    "URTI": "urti", "Bronchitis": "bron", "Pneumonia": "pneu",
    "Influenza": "flu", "Allergic sinusitis": "sinu",
}
NOTICE = "仅用于教学，不构成医疗建议或临床决策依据。"


def age_group(age):
    return "未成年" if age < 18 else "18–39" if age < 40 else "40–64" if age < 65 else "65+"


def project(row, features):
    """把一行原始记录压成课程的 x 字典。"""
    evidences = set(ast.literal_eval(row["EVIDENCES"]))
    age = int(round(float(row["AGE"])))
    x = {key: (1 if key in evidences else 0) for key in features}
    x.update(age=age_group(age), sex="男" if row["SEX"] == "M" else "女")
    return x, age


def pick(csv_path, features, pathology, min_age, require, sex):
    """按固定规则取第一条匹配的病例，规则写死，避免挑数据。"""
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for lineno, row in enumerate(csv.DictReader(handle), start=2):
            if pathology and row["PATHOLOGY"] != pathology:
                continue
            if row["PATHOLOGY"] not in PATHOLOGY:
                continue
            if sex and row["SEX"] != sex:
                continue
            try:
                evidences = set(ast.literal_eval(row["EVIDENCES"]))
                age = int(round(float(row["AGE"])))
            except Exception:
                continue
            if age < min_age or (require and require not in evidences):
                continue
            x, _ = project(row, features)
            return lineno, row, x
    raise SystemExit("没有匹配的病例，放宽条件再试")


def contributions(network, labels, evidence, target):
    """逐证据的对数似然比：log P(e|target) - log P(e)，正数表示把后验推向 target。"""
    marginal = {key: sum(network["Disease"]["cpt"][(label,)] * network[key]["cpt"][(label, value)]
                         for label in labels) for key, value in evidence.items()}
    rows = []
    for key, value in evidence.items():
        lift = log(network[key]["cpt"][(target, value)]) - log(marginal[key])
        rows.append({"key": key, "value": value, "lift": lift})
    return sorted(rows, key=lambda item: -item["lift"])


def evaluate(csv_path, features, network, tree, labels):
    """在全部五类病例上重跑，看模型搬出课程子集后还剩多少。"""
    total = correct_bn = correct_tree = 0
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["PATHOLOGY"] not in PATHOLOGY:
                continue
            try:
                x, _ = project(row, features)
            except Exception:
                continue
            truth = PATHOLOGY[row["PATHOLOGY"]]
            total += 1
            correct_bn += infer(network, "Disease", {k: x[k] for k in features})[0][0][0] == truth
            correct_tree += predict(tree, x)["label"] == truth
    return {"total": total, "bn": correct_bn / total, "tree": correct_tree / total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="原始 test.csv 路径")
    parser.add_argument("--pathology", default="Pneumonia", help="真实病名，原始拼写")
    parser.add_argument("--min-age", type=int, default=65)
    parser.add_argument("--require", default="E_123", help="必须阳性的证据码，留空则不限制")
    parser.add_argument("--sex", default="", help="M 或 F，留空不限")
    parser.add_argument("--hide", default="E_123", help="做缺失对比时隐藏的证据")
    parser.add_argument("--evaluate", action="store_true", help="顺带在全部五类病例上评估")
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()

    train, test, binary, labels = load_dataset()
    features = list(binary)                     # 顺序即位号，必须与 ddxplus.js 一致
    names = dict(binary, age="年龄段", sex="性别")
    network = estimate_network(train, binary, labels)
    tree = build_tree(train, dict(binary, age="年龄段", sex="性别"))
    target_rule = PATHOLOGY[args.pathology]

    lineno, row, x = pick(args.csv, features, args.pathology, args.min_age, args.require, args.sex)
    evidence = {key: x[key] for key in features}
    posterior, normalizer, trace = infer(network, "Disease", evidence)
    path = predict(tree, x)
    top = posterior[0][0]

    hidden = {key: value for key, value in evidence.items() if key != args.hide}
    posterior_hidden, normalizer_hidden, trace_hidden = infer(network, "Disease", hidden)
    path_hidden = predict(tree, {k: v for k, v in x.items() if k != args.hide})

    lifts = contributions(network, labels, evidence, top)

    print(f"原始文件第 {lineno} 行：{row['PATHOLOGY']}，{row['AGE']} 岁 {row['SEX']}")
    print(f"阳性证据：{'、'.join(names[k] for k in features if x[k] == 1) or '无'}")
    print(f"贝叶斯：{posterior[0][0]} {posterior[0][1]:.6f}   归一化 {normalizer:.3e}")
    print(f"决策树：{path['label']} 置信度 {path['confidence']:.3f}  路径 "
          f"{' → '.join(str(names[s['feature']]) + '=' + str(s['value']) for s in path['path'])}")
    print(f"隐藏 {names.get(args.hide, args.hide)} 后：贝叶斯 {posterior_hidden[0][0]} "
          f"{posterior_hidden[0][1]:.6f}，树 {path_hidden['label']} 置信度 {path_hidden['confidence']:.3f}")
    print("\n证据贡献（对数似然比，正数=支持当前结论）：")
    for item in lifts[:6]:
        print(f"  {names.get(item['key'], item['key']):<8} = {item['value']}   "
              f"{item['lift']:+.3f}")

    result = {
        "lineno": lineno, "row": row, "x": x, "names": names, "features": features,
        "posterior": posterior, "normalizer": normalizer, "trace": trace, "path": path,
        "posterior_hidden": posterior_hidden, "normalizer_hidden": normalizer_hidden,
        "path_hidden": path_hidden, "hidden_key": args.hide, "lifts": lifts,
        "target": target_rule, "tree_size": tree_size(tree),
    }
    if args.evaluate:
        stats = evaluate(args.csv, features, network, tree, labels)
        result["evaluation"] = stats
        print(f"\n全部五类病例 {stats['total']} 条：贝叶斯 {stats['bn']:.4f}，决策树 {stats['tree']:.4f}")

    if args.html:
        args.html.write_text(render(result), encoding="utf-8")
        print(f"\n已写出 {args.html}")


def flip(posterior):
    """把后验列表转成可读字符串。"""
    return " | ".join(f"{label} {value:.4f}" for label, value in posterior)


def render(result):
    row, x, names = result["row"], result["x"], result["names"]
    features = result["features"]
    labels_zh = {"urti": "上呼吸道感染", "bron": "支气管炎", "pneu": "肺炎",
                 "flu": "流感", "sinu": "过敏性鼻窦炎"}

    def bar(label, prob):
        width = max(prob * 100, 0.4)
        return (f'<div class="row"><span class="lab">{escape(labels_zh.get(label, label))}</span>'
                f'<span class="track"><i style="width:{width:.2f}%"></i></span>'
                f'<span class="pct">{prob:.2%}</span></div>')


    positives = "".join(
        f'<li>{escape(names.get(key, key))}（{key}）</li>' for key in features if x[key] == 1
    ) or "<li>无</li>"
    negatives = "".join(
        f'<li>{escape(names.get(key, key))}（{key}）</li>' for key in features if x[key] == 0
    )
    bars = "".join(bar(label, prob) for label, prob in result["posterior"])
    bars_hidden = "".join(bar(label, prob) for label, prob in result["posterior_hidden"])
    steps = "".join(
        f'<li>{i}. {escape(names.get(step["feature"], step["feature"]))} = '
        f'{escape(str(step["value"]))}'
        f'{"（回退）" if step["fallback"] else ""}</li>'
        for i, step in enumerate(result["path"]["path"], 1)
    )
    lifts = "".join(
        f'<tr><td>{escape(names.get(item["key"], item["key"]))}</td><td>{item["value"]}</td>'
        f'<td class="{"pos" if item["lift"] > 0 else "neg"}">{item["lift"]:+.3f}</td></tr>'
        for item in result["lifts"]
    )
    trace = "".join(
        f'<li>消去 {step["variable"]}：桶内 {len(step["input_scopes"])} 个因子，'
        f'乘积 {step["product_rows"]} 行 → 结果 {len(step["result"])} 行'
        f'（scope {escape(str(step["result_scope"]))}）</li>'
        for step in result["trace"]
    ) or "<li>全部证据已观测，没有隐藏变量，无需消元</li>"
    hidden_name = names.get(result["hidden_key"], result["hidden_key"])

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>完整数据集病例推导</title>
<style>
body{{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:820px;margin:0 auto;
padding:40px 28px;color:#1d1d1b;line-height:1.7;background:#fbfbfa}}
h1{{font-size:22px;font-weight:500;margin:0 0 6px}}
h2{{font-size:15px;font-weight:500;margin:28px 0 10px;padding-bottom:6px;
border-bottom:1px solid #e4e4df}}
.card{{background:#fff;border:1px solid #e8e8e3;border-radius:12px;padding:18px 22px;margin:14px 0}}
.row{{display:flex;align-items:center;gap:12px;margin:9px 0;font-size:14px}}
.lab{{width:110px;flex:none;color:#454540}}
.track{{flex:1;height:8px;background:#f0efea;border-radius:4px;overflow:hidden}}
.track i{{display:block;height:100%;background:#2f7a4d;border-radius:4px}}
.pct{{width:74px;flex:none;text-align:right;font-variant-numeric:tabular-nums;color:#454540}}
ul{{margin:6px 0 6px 18px;padding:0}} li{{margin:3px 0;font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #eee;padding:7px 10px;text-align:left}}
th{{color:#6a6a64;font-weight:400;font-size:13px}}
.pos{{color:#2f7a4d}} .neg{{color:#a33}}
.note{{color:#6a6a64;font-size:13px}}
</style></head><body>
<h1>从完整 DDXPlus 数据集导入的病例</h1>
<p class="note">{escape(NOTICE)}</p>
<section class="card">
<p><strong>原始文件第 {result['lineno']} 行</strong>　真实标签：{escape(row['PATHOLOGY'])}　
年龄 {escape(row['AGE'])}　性别 {escape(row['SEX'])}</p>
<p class="note">原始记录含 49 类疾病、223 个证据；这里只取课程子集的 16 个二元证据，
年龄分四箱、性别取 M/F。投影后与课程模型完全兼容。</p>
<p>阳性证据：</p><ul>{positives}</ul>
<p>阴性证据：</p><ul>{negatives}</ul>
</section>
<h2>贝叶斯后验</h2>
<section class="card">{bars}
<p class="note">归一化分母 Z = {result['normalizer']:.6e}</p></section>
<h2>消元过程</h2>
<section class="card"><ul>{trace}</ul></section>
<h2>决策树路径</h2>
<section class="card"><ul>{steps}</ul>
<p class="note">预测 {escape(labels_zh.get(result['path']['label'], result['path']['label']))}，
置信度 {result['path']['confidence']:.3f}，树规模 {result['tree_size']['nodes']} 节点 /
{result['tree_size']['leaves']} 叶子 / 深 {result['tree_size']['depth']}</p></section>
<h2>证据贡献</h2>
<section class="card"><table><thead><tr><th>证据</th><th>取值</th>
<th>log P(e|结论) − log P(e)</th></tr></thead><tbody>{lifts}</tbody></table>
<p class="note">正数表示把后验推向当前结论，绝对值越大越关键。</p></section>
<h2>隐藏 {escape(hidden_name)} 之后</h2>
<section class="card">{bars_hidden}
<p class="note">贝叶斯：{escape(result['posterior_hidden'][0][0])}
{result['posterior_hidden'][0][1]:.6f}，Z 从 {result['normalizer']:.3e} 变为
{result['normalizer_hidden']:.3e}；决策树停在
{escape(labels_zh.get(result['path_hidden']['label'], result['path_hidden']['label']))}，
置信度 {result['path_hidden']['confidence']:.3f}，
{'触发回退' if result['path_hidden']['fallback'] else '未回退'}</p></section>
</body></html>"""


if __name__ == "__main__":
    main()
