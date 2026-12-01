"""按阶段检查手写进度。

    python -B python-lab/check_step.py

每段都会独立跑，没写的函数显示 ⏳，写错了显示 ❌ 并给出期望值。
从 ⏳ 最小序号开始填，前面的绿了再往后走。
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPORT = []


def stage(title, check):
    try:
        detail = check()
        REPORT.append(("✅", title, detail or ""))
    except NotImplementedError as exc:
        REPORT.append(("⏳", title, str(exc)))
    except AssertionError as exc:
        REPORT.append(("❌", title, f"断言失败：{exc}"))
    except Exception:
        line = traceback.format_exc().strip().splitlines()[-1]
        REPORT.append(("❌", title, line))


def all_features(features):
    return dict(features, age="年龄段", sex="性别")


def stage_data():
    from data import load_dataset

    train, test, features, labels = load_dataset()
    assert len(train) == 4000 and len(test) == 1000, "训练/测试条数应为 4000 / 1000"
    assert len(features) == 16 and len(labels) == 5, "特征 16 个、疾病 5 种"
    assert test[156]["label"] == "urti", "test[156] 的真实标签是 urti"
    assert test[156]["x"]["E_123"] == 0, "test[156] 的 COPD 史应为 0"
    return "4000 / 1000 条，16 特征 5 疾病"


def stage_entropy():
    from tree import entropy

    assert entropy([{"label": "a"}, {"label": "b"}]) == 1.0, "对半二分应该是 1 bit"
    assert entropy([{"label": "a"}] * 3) == 0, "纯节点熵为 0"
    value = entropy([{"label": "a"}] * 3 + [{"label": "b"}])
    assert abs(value - 0.8112781244) < 1e-9, f"3:1 应为 0.811278，你算出 {value}"
    return "1.0 / 0 / 0.811278 三档都对"


def stage_split():
    from tree import score_split

    rows = [
        {"label": "a", "x": {"F": 1}}, {"label": "a", "x": {"F": 1}},
        {"label": "b", "x": {"F": 0}}, {"label": "b", "x": {"F": 0}},
    ]
    gain, groups = score_split(rows, "F")
    assert abs(gain - 1.0) < 1e-9, f"完全切开的增益应为 1.0，你算出 {gain}"
    assert len(groups) == 2 and all(len(g) == 2 for g in groups.values()), "应切成两个 2 条的子集"
    flat = [{"label": "a", "x": {"F": 1}}] * 2 + [{"label": "b", "x": {"F": 1}}] * 2
    gain2, _ = score_split(flat, "F")
    assert abs(gain2) < 1e-12, f"取值全相同时增益应为 0，你算出 {gain2}"
    return "增益 1.0 / 0 两档都对"


def stage_build():
    from data import load_dataset
    from tree import build_tree, tree_size

    toy = [
        {"label": "a", "x": {"F": 1, "G": 0}}, {"label": "a", "x": {"F": 1, "G": 1}},
        {"label": "b", "x": {"F": 0, "G": 0}}, {"label": "b", "x": {"F": 0, "G": 1}},
    ]
    node = build_tree(toy, {"F": "F", "G": "G"}, max_depth=4, min_leaf=1)
    assert node["feature"] == "F", f"玩具用例的根应该是 F，你切成 {node.get('feature')}"
    assert len(node["children"]) == 2, "F 应切出两条分支"
    assert all("children" not in child for child in node["children"].values()), "两条分支应该已经纯净"

    train, _, features, _ = load_dataset()
    tree = build_tree(train, all_features(features))
    size = tree_size(tree)
    assert tree["feature"] == "E_123", f"真实数据的根节点应是 E_123，你算出 {tree.get('feature')}"
    assert size == {"nodes": 17, "leaves": 9, "depth": 4}, f"应为 17 节点 9 叶子 深 4，你算出 {size}"
    return "玩具树正确；真实树 17 节点 / 9 叶子 / 深 4"


def stage_predict():
    from data import load_dataset
    from tree import build_tree, predict

    train, test, features, _ = load_dataset()
    tree = build_tree(train, all_features(features))
    case = test[156]

    full = predict(tree, case["x"])
    assert full["label"] == "urti", f"完整证据应判 urti，你判 {full['label']}"
    assert abs(full["confidence"] - 0.8491083676) < 1e-9, f"置信度应是 0.849108，你算出 {full['confidence']}"
    assert not full["fallback"], "证据齐全时不该触发回退"
    assert [step["feature"] for step in full["path"]] == ["E_123", "E_88", "E_97", "E_94"], \
        f"路径不对：{[step['feature'] for step in full['path']]}"

    hidden = {key: value for key, value in case["x"].items() if key != "E_123"}
    miss = predict(tree, hidden)
    assert miss["fallback"] is True, "缺 E_123 时应当在根节点回退"
    assert len(miss["path"]) == 1, f"路径应只走一层，你走了 {len(miss['path'])} 层"
    assert miss["path"][0]["value"] is None, "回退那一层的取值应是 None"
    assert miss["label"] == "bron", f"平票按代码序应取 bron，你取到 {miss['label']}"
    assert abs(miss["confidence"] - 0.2) < 1e-12, f"置信度应为 0.2，你算出 {miss['confidence']}"
    return "完整路径 4 层判 urti；缺 E_123 时在根回退"


def stage_network():
    from data import load_dataset
    from bayes import estimate_network

    train, _, features, labels = load_dataset()
    net = estimate_network(train, features, labels)
    prior = net["Disease"]["cpt"]
    assert len(prior) == 5, "先验应有 5 个键"
    assert abs(sum(prior.values()) - 1) < 1e-12, "先验之和应为 1"

    cpt = net["E_123"]["cpt"]
    assert len(cpt) == 10, f"证据节点应有 5×2=10 行，你有 {len(cpt)} 行"
    for label in labels:
        total = cpt[(label, 0)] + cpt[(label, 1)]
        assert abs(total - 1) < 1e-12, f"{label} 的两行之和应为 1，实际 {total}"
    assert abs(cpt[("urti", 0)] - 0.998753) < 1e-5, f"P(无COPD|urti) 应约 0.998753，你算出 {cpt[('urti', 0)]}"
    assert abs(cpt[("bron", 0)] - 0.201995) < 1e-5, f"P(无COPD|bron) 应约 0.201995，你算出 {cpt[('bron', 0)]}"
    return "先验 5 行归一；E_123 两行和为 1"


TOY_LABELS = ["urti", "bron", "pneu", "flu", "sinu"]


def toy_cpt():
    """合成的二元 CPT，5 个疾病、P(否)=0.8、P(是)=0.2。

    restrict / multiply / sum_out 只测结构，不需要真实参数，
    这样这三段不依赖 TODO 5 也能单独跑。
    """
    return {(label, value): (0.8 if value == 0 else 0.2) for label in TOY_LABELS for value in (0, 1)}


def stage_restrict():
    from bayes import restrict

    cpt = toy_cpt()
    scope, table = restrict(("Disease", "E_123"), cpt, {"E_123": 0})
    assert scope == ("Disease",), f"观测列应被摘掉，scope 应剩 ('Disease',)，你返回 {scope}"
    assert len(table) == 5, f"10 行里只有 e=0 的 5 行符合证据，你剩 {len(table)} 行"
    assert abs(table[("urti",)] - 0.8) < 1e-12, f"留下的应是 e=0 那一行，你算出 {table[('urti',)]}"

    scope2, table2 = restrict(("Disease",), {("urti",): 0.2, ("bron",): 0.2}, {"E_123": 0})
    assert scope2 == ("Disease",) and len(table2) == 2, "没有观测列的因子应原样保留"
    return "10 行擦成 5 行，未观测的因子不动"


def stage_multiply():
    from bayes import multiply

    prior = {(label,): 0.2 for label in TOY_LABELS}
    cpt = toy_cpt()
    scope, table = multiply((("Disease",), prior), (("Disease", "E_123"), cpt))
    assert scope == ("Disease", "E_123"), f"合成 scope 应保留两列，你返回 {scope}"
    assert len(table) == 10, f"5 行乘 10 行应得 10 行，你算出 {len(table)} 行"
    assert abs(table[("urti", 0)] - 0.2 * 0.8) < 1e-12, f"共享变量同值的行应相乘，你算出 {table[('urti', 0)]}"
    assert abs(table[("bron", 1)] - 0.2 * 0.2) < 1e-12, "另一条分支别搞错"

    left = (("A",), {("x",): 2.0, ("y",): 3.0})
    right = (("B",), {("p",): 5.0})
    scope2, table2 = multiply(left, right)
    assert scope2 == ("A", "B") and len(table2) == 2, "没有共享变量时应做笛卡尔积，2×1=2 行"
    return "5×10 → 10 行；无共享变量时 2×1 → 2 行"


def stage_sum_out():
    from bayes import sum_out

    scope, table = sum_out((("Disease", "E_123"), toy_cpt()), "E_123")
    assert scope == ("Disease",), f"求和后应只剩 Disease，你返回 {scope}"
    assert len(table) == 5, f"应剩 5 行，你剩 {len(table)} 行"
    assert all(abs(weight - 1) < 1e-12 for weight in table.values()), "两行相加恒为 1，权重应全为 1.0"
    return "10 → 5 行，权重全 1.0"


def stage_infer():
    from data import load_dataset
    from bayes import estimate_network, infer

    train, test, features, labels = load_dataset()
    net = estimate_network(train, features, labels)
    case = test[156]
    evidence = {key: value for key, value in case["x"].items() if key in features}

    posterior, normalizer, trace = infer(net, "Disease", evidence)
    assert len(posterior) == 5, "后验应有 5 项"
    assert abs(sum(value for _, value in posterior) - 1) < 1e-9, "后验之和应为 1"
    assert posterior[0][0] == "urti", f"第一名应是 urti，你返回 {posterior[0][0]}"
    assert posterior == sorted(posterior, key=lambda item: -item[1]), "必须按概率降序"
    assert trace == [], "全证据时没有隐藏变量，不该有消元步骤"
    assert abs(normalizer - 0.001071828335647425) < 1e-12, f"分母应约 0.00107183，你算出 {normalizer}"

    hidden = {key: value for key, value in evidence.items() if key != "E_123"}
    _, normalizer2, trace2 = infer(net, "Disease", hidden)
    assert len(trace2) == 1, f"缺 1 个证据应恰好 1 步消元，你走了 {len(trace2)} 步"
    assert trace2[0]["variable"] == "E_123", "消的应该是 E_123"
    assert trace2[0]["product_rows"] == 10, f"桶内乘积应 10 行，你算出 {trace2[0]['product_rows']}"
    assert trace2[0]["result_scope"] == ("Disease",), "消元后 scope 应收缩成 ('Disease',)"
    assert abs(normalizer2 - 0.0010731664484263516) < 1e-15, "隐藏后分母应变成 0.00107317"
    return "全证据 0 步、缺 1 证 1 步，分母对得上"


def stage_e2e():
    from data import load_dataset
    from bayes import estimate_network, infer
    from tree import build_tree, predict

    train, test, features, labels = load_dataset()
    feats = all_features(features)
    net = estimate_network(train, features, labels)
    pruned = build_tree(train, feats, 4, 8)
    base = build_tree(train, feats, None, 1)

    def acc(classifier):
        return sum(1 for row in test if classifier(row["x"]) == row["label"]) / len(test)

    binary = lambda x: infer(net, "Disease", {k: x[k] for k in features if k in x})[0][0][0]
    scores = {
        "贝叶斯网络": acc(binary),
        "预剪枝树": acc(lambda x: predict(pruned, x)["label"]),
        "未剪枝树": acc(lambda x: predict(base, x)["label"]),
    }
    assert abs(scores["贝叶斯网络"] - 0.978) < 1e-3, f"贝叶斯应约 0.978，你算出 {scores['贝叶斯网络']:.4f}"
    assert abs(scores["预剪枝树"] - 0.858) < 1e-3, f"预剪枝应约 0.858，你算出 {scores['预剪枝树']:.4f}"
    assert abs(scores["未剪枝树"] - 0.965) < 1e-3, f"未剪枝应约 0.965，你算出 {scores['未剪枝树']:.4f}"
    return " | ".join(f"{name} {value:.4f}" for name, value in scores.items())


STAGES = [
    ("读数据 data.py（已给）", stage_data),
    ("TODO 1  entropy", stage_entropy),
    ("TODO 2  score_split", stage_split),
    ("TODO 3  build_tree", stage_build),
    ("TODO 4  predict", stage_predict),
    ("TODO 5  estimate_network", stage_network),
    ("TODO 6  restrict", stage_restrict),
    ("TODO 7  multiply", stage_multiply),
    ("范例 sum_out（已给）", stage_sum_out),
    ("TODO 8  infer", stage_infer),
    ("端到端 三个准确率", stage_e2e),
]

for title, check in STAGES:
    stage(title, check)

width = max(len(title) for title, _ in STAGES)
for mark, title, detail in REPORT:
    print(f"{mark}  {title.ljust(width)}  {detail}")

done = sum(1 for mark, _, _ in REPORT if mark == "✅")
print(f"\n完成 {done} / {len(STAGES)}")
next_todo = next((title for mark, title, _ in REPORT if mark != "✅"), None)
if next_todo:
    print(f"下一步：{next_todo}")
else:
    print("全绿了，去跑 run.py 那三条命令。")
