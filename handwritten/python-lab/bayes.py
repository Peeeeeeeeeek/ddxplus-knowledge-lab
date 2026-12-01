"""从训练集估计 CPT，并对离散贝叶斯网络执行变量消元。

因子统一表示成 (scope, table) 两元组：
    scope  变量名元组，顺序就是 table 键里各列的顺序
    table  dict，键是取值元组，值是权重（稀疏，不存全表）

sum_out 已经写好，可以当范例先读一遍，看清 (scope, table) 是怎么被挪动的。
"""
from collections import Counter, defaultdict
from functools import reduce


def estimate_network(rows, features, labels, alpha=1.0):
    """返回 network：节点名 -> {"parents": tuple, "domain": tuple, "cpt": dict}。

    - Disease 没有父节点，domain 是全部疾病，cpt 的键是 (疾病,)
    - 每个证据节点父节点都是 Disease，domain 是 (0, 1)，
      cpt 的键是 (疾病, 0) 和 (疾病, 1)，也就是 P(否|疾病) 和 P(是|疾病)
    - 用拉普拉斯平滑 alpha：分子加 alpha，分母加 alpha × 该节点的取值个数
      （Disease 加 5α，证据节点加 2α）
    - 平滑之后同一疾病下两行概率之和必须正好是 1，这条最好拿断言卡一下
    """
    raise NotImplementedError("TODO 5：先数 Disease 的频次，再按疾病数每个证据的“是”次")


def restrict(scope, table, evidence):
    """代入证据：固定已观测的列，把符合的行留下来，再把那些列从 scope 摘掉。

    返回新的 (scope, table)。
    两个要点：
      - 只保留「固定列等于观测值」的行，其余行删掉（这是把证据吸收进概率）
      - 被观测的列要从 scope 里移除，因为它不再是变量，只剩一个确定值
    如果 scope 里的变量一个都没被观测，原样返回即可。
    """
    raise NotImplementedError("TODO 6：记录固定列下标 → 过滤行 → 摘掉列")


def multiply(left, right):
    """两张因子相乘（就是概率图里的 join），返回合成后的 (scope, table)。

    - 新 scope 先放左表全部变量，再放右表独有的变量
    - 共享变量出现在两表的列下标不同，要先找出成对下标
    - 只有共享变量取到相同值的那一对行才合并，权重相乘
    - 两表没有共享变量时，所有行对都能组合（笛卡尔积）
    例：5 行的 (Disease,) 乘 10 行的 (Disease,E_123)，得到 10 行的 (Disease,E_123)。
    """
    raise NotImplementedError("TODO 7：配对共享列，遍历行对相乘")


def sum_out(factor, variable):
    """对 variable 求和（边缘化），把它从 scope 里删掉。

    这是范例，照这个风格写其他三个就行。
    """
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    # 删掉这一列后，取值相同的行会撞到一起，把权重累加即完成求和。
    for values, weight in table.items():
        result[values[:index] + values[index + 1:]] += weight
    return scope[:index] + scope[index + 1:], dict(result)


def infer(network, query, evidence, order=None):
    """变量消元，返回 (排序后的后验, 归一化分母, 消元记录)。

    evidence 只放已知证据，未知证据直接不写这个键——这就是“不知道”的表达方式。
    order 是消元顺序，默认取 network 的插入顺序里剔除 query 和已观测变量。

    主循环每轮四件事：
      1. 取桶：所有 scope 里含当前变量的因子
      2. 桶内全部相乘
      3. 对当前变量求和，得到 scope 收缩后的新因子
      4. 把用掉的因子从因子集合里删掉，把新因子放回去

    循环结束时只剩 query 这一列，即 P(query 取值, 证据)；
    求和得到 P(证据) 当分母，逐行除完按概率降序返回。
    每轮往 trace 里追加一条：
      {"variable", "input_scopes", "product_rows", "result_scope", "result"}
    其中 result 是 [{"values": 取值元组, "weight": 权重}, ...]，供报告展开。
    """
    raise NotImplementedError("TODO 8：建初始因子 → 逐变量取桶消元 → 归一化")
