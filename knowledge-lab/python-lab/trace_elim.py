"""逐步打印变量消元：因子清单、桶内容、乘积行数、求和后的新因子。

只是观察用的脚手架，不参与 run.py 的流程。
    python python-lab/trace_elim.py            # 默认隐藏 E_123
    python python-lab/trace_elim.py E_123 E_79 # 隐藏多个
"""
import sys
from functools import reduce
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bayes import estimate_network, multiply, restrict, sum_out
from data import load_dataset

HIDE = sys.argv[1:] or ["E_123"]

train, test, features, labels = load_dataset()
network = estimate_network(train, features, labels)

case = test[156]
evidence = {key: value for key, value in case["x"].items() if key in features}
for key in HIDE:
    evidence.pop(key, None)


def brief(scope, table, limit=3):
    """把 (scope, table) 压成一行字符串，只看前几行。"""
    items = list(table.items())[:limit]
    pairs = ", ".join(
        f"{dict(zip(scope, values))}→{weight:.4g}" for values, weight in items
    )
    tail = "" if len(table) <= limit else f" … 共 {len(table)} 行"
    return pairs + tail


# 第一步：把每张 CPT 代入已知证据，得到初始因子集合。
# 键名只用于打印，真正的因子是 (scope, table)。
factors = []
for name, node in network.items():
    scope, table = restrict(node["parents"] + (name,), node["cpt"], evidence)
    factors.append({"name": name, "scope": scope, "table": table})

print(f"病例 {case['id']}，真实标签 {case['label']}，隐藏 {HIDE}")
print(f"观测到的证据 {len(evidence)} 项，初始因子 {len(factors)} 个\n")

print("先验因子（没有父节点的 Disease，5 行）：")
print(f"  {brief(factors[0]['scope'], factors[0]['table'])}\n")

observed = [f for f in factors if f["name"] in evidence]
print(f"已观测的 {len(observed)} 个证据因子：scope 从 (Disease, E_i) 裁成 (Disease,)，剩 5 行。")
print("这 5 行就是 P(e_i = 观测值 | d)，证据本身已经被吸收进概率里了。前三个：")
for factor in observed[:3]:
    print(f"  {factor['name']:<6} scope={factor['scope']} {brief(factor['scope'], factor['table'])}")

waiting = [f for f in factors if f["name"] not in evidence and f["name"] != "Disease"]
print(f"\n还没消元的隐藏证据 {len(waiting)} 个：scope 仍是 (Disease, E_i)，10 行，等被求和。")
for factor in waiting:
    print(f"  {factor['name']:<6} scope={factor['scope']} {brief(factor['scope'], factor['table'])}")

# 第二步：按消元序逐个变量做「取桶 → 相乘 → 求和 → 放回」。
query = "Disease"
hidden = [key for key in network if key != query and key not in evidence]
print(f"\n消元序（就是 network 的插入顺序里剔除查询变量和证据）：{hidden or '空'}")
for step, variable in enumerate(hidden, 1):
    bucket = [f for f in factors if variable in f["scope"]]
    print(f"\n第 {step} 步，消去 {variable}，桶里有 {len(bucket)} 个因子：")
    for factor in bucket:
        print(f"  {factor['name']:<6} scope={factor['scope']} {brief(factor['scope'], factor['table'])}")

    product = reduce(multiply, [(f["scope"], f["table"]) for f in bucket])
    print(f"  相乘后 scope={product[0]}，{len(product[1])} 行")
    print(f"    {brief(product[0], product[1])}")

    scope, table = sum_out(product, variable)
    print(f"  对 {variable} 求和后 scope={scope}，{len(table)} 行")
    print(f"    {brief(scope, table)}")

    # 桶里的因子已经用掉，换成求和结果，保证该变量不再出现在任何因子里。
    factors = [f for f in factors if variable not in f["scope"]]
    factors.append({"name": f"Σ{variable}", "scope": scope, "table": table})

# 第三步：把剩下的因子全部相乘，只剩查询变量，再归一化。
final_scope, final_table = reduce(multiply, [(f["scope"], f["table"]) for f in factors])
normalizer = sum(final_table.values())
print(f"\n剩余 {len(factors)} 个因子相乘，scope={final_scope}，{len(final_table)} 行")
for values, weight in sorted(final_table.items(), key=lambda item: -item[1]):
    print(f"  {values[0]:<6} P(证据, 疾病)={weight:.6e}  →  后验 {weight / normalizer:.6f}")
print(f"\nnormalizer = P(证据) = {normalizer:.12f}")
