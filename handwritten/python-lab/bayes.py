"""从训练集估计 CPT，并对离散贝叶斯网络执行变量消元。

因子统一表示成 (scope, table) 两元组：
    scope  变量名元组，顺序就是 table 键里各列的顺序
    table  dict，键是取值元组，值是权重（稀疏，不存全表）
"""
from collections import Counter, defaultdict
from functools import reduce


def estimate_network(rows, features, labels, alpha=1.0):
    """估出先验和每个 P(证据 | 疾病)，拉普拉斯平滑 alpha 默认 1。"""
    if not rows or not alpha > 0:
        raise ValueError("需要非空训练集和正的平滑系数")

    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature) for row in rows
        for feature in features if row["x"][feature] == 1
    )

    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}
    for feature in features:
        cpt = {}
        for label in labels:
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 0] = 1 - p
            cpt[label, 1] = p
        network[feature] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network


def restrict(scope, table, evidence):
    """代入证据：只留匹配的行，再把已观测的列从 scope 摘掉。"""
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    """两张因子相乘：共享变量取值相同的行才合并，权重相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    """对 variable 求和（边缘化），把它从 scope 里删掉。"""
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, weight in table.items():
        result[values[:index] + values[index + 1:]] += weight
    return scope[:index] + scope[index + 1:], dict(result)


def infer(network, query, evidence, order=None):
    """变量消元，返回 (排序后的后验, 归一化分母, 消元记录)。"""
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")

    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序须恰好包含全部隐藏变量")

    # 第一步：把每张 CPT 代入证据，变成因子。观测过的因子 scope 会缩短，没观测的保持原样。
    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]

    trace = []
    for variable in order:
        # 桶：所有含这个变量的因子。不含它的因子跟这一步无关，留到后面。
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        trace.append({
            "variable": variable, "input_scopes": [factor[0] for factor in bucket],
            "product_rows": len(product[1]), "result_scope": scope,
            "result": [{"values": values, "weight": p} for values, p in table.items()],
        })
        # 用过的因子已经算完，换成求和结果，保证这个变量不再出现在任何因子里。
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [(value, final.get((value,), 0) / normalizer) for value in network[query]["domain"]]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace
