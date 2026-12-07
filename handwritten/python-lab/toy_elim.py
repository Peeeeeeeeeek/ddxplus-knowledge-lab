"""把变量消元摊在一个能手算的小网络里。

只有 2 个疾病、2 个证据，所有数字都可以用笔核对。
前半段手工调用三次原语，后半段调 infer，两边的结果必须一样。

    python -B python-lab/toy_elim.py
"""
from bayes import infer, multiply, restrict, sum_out

# 手造网络：Disease -> E1, Disease -> E2。先验 0.6 / 0.4。
network = {
    "Disease": {"parents": (), "domain": ("A", "B"), "cpt": {("A",): 0.6, ("B",): 0.4}},
    "E1": {"parents": ("Disease",), "domain": (0, 1),
           "cpt": {("A", 0): 0.2, ("A", 1): 0.8, ("B", 0): 0.8, ("B", 1): 0.2}},
    "E2": {"parents": ("Disease",), "domain": (0, 1),
           "cpt": {("A", 0): 0.7, ("A", 1): 0.3, ("B", 0): 0.1, ("B", 1): 0.9}},
}
EVIDENCE = {"E1": 1}


def show(title, factor, names=None):
    """把一个因子打成小表格。"""
    scope, table = factor
    names = names or scope
    print(f"  {title}  scope={scope}")
    for values, weight in table.items():
        row = " ".join(f"{n}={v}" for n, v in zip(scope, values)) or "(常数)"
        print(f"    {row:<22} {weight:g}")
    print(f"    → {len(table)} 行\n")
    return factor


print("网络：Disease → E1、E2。先验 A=0.6、B=0.4")
print("观测：E1=1（咳嗽为是），E2 未知（不知道）")
print("问题：P(疾病 | E1=1)\n")

print("【一】把三张 CPT 代入证据，变成因子")
prior = show("先验", restrict(("Disease",), network["Disease"]["cpt"], EVIDENCE))
e1 = show("E1 因子（只留 E1=1 的行）", restrict(("Disease", "E1"), network["E1"]["cpt"], EVIDENCE))
e2 = show("E2 因子（没观测，原样 4 行）", restrict(("Disease", "E2"), network["E2"]["cpt"], EVIDENCE))

print("【二】消去 E2：桶里只有它自己，直接对 E2 求和")
scope, table = sum_out(e2, "E2")
print(f"  求和后 scope={scope}，{len(table)} 行，每行权重 {[round(w, 6) for w in table.values()]}")
print("  为什么恒为 1：0.7+0.3=1、0.1+0.9=1，两个取值加起来必然是概率总和\n")

print("【三】剩下的因子全部相乘")
f1 = multiply(prior, e1)
show("先验 × E1", f1)
final = multiply(f1, (scope, table))
show("再乘 E2 的求和结果", final)

total = sum(final[1].values())
print(f"  normalizer = P(E1=1) = {total:g}")
for (disease,), weight in final[1].items():
    print(f"  P({disease} | E1=1) = {weight:g} / {total:g} = {weight / total:.6f}")

print("\n【四】换成 infer，结果应该完全一样")
posterior, normalizer, trace = infer(network, "Disease", EVIDENCE)
print(f"  infer：{[(d, round(p, 6)) for d, p in posterior]}")
print(f"  normalizer = {normalizer:g}")
print(f"  消元记录 {len(trace)} 步：", [(t['variable'], t['product_rows'],
                                        len(t['result'])) for t in trace])

print("\n【五】反例：把 E2 也观测成 0，而不是说“不知道”")
posterior2, _, trace2 = infer(network, "Disease", {"E1": 1, "E2": 0})
print(f"  填 E2=0：{[(d, round(p, 6)) for d, p in posterior2]}，消元 {len(trace2)} 步")
print("  B 的份额从 14.3% 掉到 2.3%：B 这个病本来就少 (0.4)，")
print("  观测到 E2=0 在 B 下只有 0.1 的概率，连乘两次把 B 压死了。这不是“不知道”，是凭空造了一条证据")
