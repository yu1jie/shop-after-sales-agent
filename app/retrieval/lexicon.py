"""客服场景的同义词表与类目词典。

存在的理由（实测）：
    用户说「鞋底开了」，知识库里写的是「开胶」；用户说「针织开衫」，
    政策里写的是「服饰、鞋靴、小家电类商品」。词面对不上，BM25 就召不回。

    这不是"模型不够聪明"，是**领域词表缺失**。同义词表是同义扩展里最便宜的一层：
    0 延迟、完全可复现、可审计，而且能直接当 query rewrite 的 baseline ——
    如果词表已经够用，就不必再花钱调模型。

设计原则：
    1. 只扩「高价值低噪声」的词 —— 类目、质量问题、物流、售后动作。
       不扩虚词和语气词（咋整、能不能），它们扩了也不增加信息量。
    2. 触发词长度 ≥ 2。单字「退」到处都是，用它当触发词会无差别命中。
    3. 每次最多补 MAX_EXPANSIONS 个词。扩太多会把 BM25 的分数摊薄，
       等于自己制造了一遍 §23 的"单字稀释"问题。
"""
from __future__ import annotations

MAX_EXPANSIONS = 6

# ---------------------------------------------------------------- 类目词典
# 商品名/口语说法 -> 政策里使用的类目词。
# 政策原文写的是「服饰、鞋靴、小家电类商品」，用户只会说「卫衣」「帆布鞋」。
CATEGORY_LEXICON: dict[str, tuple[str, ...]] = {
    "服饰": (
        "t恤", "短袖", "阔腿裤", "卫衣", "大衣", "牛仔裤", "衬衫",
        "针织开衫", "开衫", "羽绒服", "家居服", "衣服", "上衣", "外套",
    ),
    "鞋靴": (
        "跑鞋", "帆布鞋", "马丁靴", "凉拖", "拖鞋", "皮鞋",
        "篮球鞋", "雪地靴", "老爹鞋", "运动鞋", "鞋",
    ),
    "食品": (
        "坚果", "曲奇", "咖啡", "螺蛳粉", "牛肉干", "蜂蜜",
        "食品", "零食", "吃的",
    ),
    "小家电": (
        "榨汁杯", "热水壶", "电水壶", "炸锅", "牙刷",
        "加湿器", "吹风机", "电器", "小家电", "家电",
    ),
}

# 单字类目词：只用于**判断类目**，不进检索。
# 它们当检索词会稀释分数（§23 的老问题），但判断"这是鞋还是衣服"极其可靠 ——
# 「鞋底开了」没有别的线索，一个「鞋」字就够了。
CATEGORY_SINGLE: dict[str, str] = {
    "鞋": "鞋靴", "靴": "鞋靴",
    "衣": "服饰", "裤": "服饰", "裙": "服饰", "袜": "服饰",
}

# ---------------------------------------------------------------- 同义词表
# 规范词 -> 用户可能说的各种版本。
# 规范词必须**在知识库里真实出现**，否则扩了也是无效 token。
SYNONYM_TABLE: dict[str, tuple[str, ...]] = {
    "质量问题": (
        "开胶", "脱胶", "断底", "脱线", "开线", "走线", "破洞",
        "破损", "破了", "烂了", "掉色", "褪色", "色差", "起球",
        "变形", "拉链坏", "无法开机", "开不了机", "不能开机",
        "没反应", "不工作", "不转", "异响", "噪音", "漏气", "漏液",
        "变质", "过期", "发霉", "异味",
    ),
    "退换": (
        "退货", "退款", "退换", "退回去", "退回来", "换货", "换新", "调换",
        "退货款", "退换货",
    ),
    "尺码": (
        "鞋码", "码数", "尺寸", "大小", "号数",
    ),
    "运费": (
        "邮费", "快递费", "邮寄费", "运费", "运费钱",
    ),
    "运费承担": (
        "包邮", "运费谁出", "运费谁付", "运费谁承担",
    ),
    "合作快递": (
        "什么快递", "发什么快递", "哪家快递", "顺丰", "发顺丰", "选顺丰",
    ),
    "物流": (
        "快递", "运单", "单号", "到哪了", "配送", "派送", "物流",
    ),
    "发货": (
        "发出", "出库", "寄出", "什么时候发",
    ),
    "改地址": (
        "换地址", "地址写错", "改收货地址", "改地址",
    ),
    "发票": (
        "开票", "报销", "发票", "专票", "普票", "增值税",
    ),
    "优惠": (
        "打折", "降价", "满减", "优惠券", "便宜", "少点", "便宜点",
    ),
}


# 词典里所有"口语说法"的集合。OOV 判定要用它：
# 「邮费」不在 68 篇语料的词表里，但我们明确知道它等于「运费」，
# 那就不是"知识库没覆盖"，只是"换了个说法"。见 pipeline.oov_terms()。
KNOWN_VARIANTS: frozenset[str] = frozenset(
    v.lower()
    for variants in SYNONYM_TABLE.values()
    for v in variants
) | frozenset(t.lower() for ts in CATEGORY_LEXICON.values() for t in ts)


def _hit(trigger: str, text: str) -> bool:
    return len(trigger) >= 2 and trigger in text


def category_of(text: str) -> str:
    """从文本里认出商品类目（中文类目词）。认不出返回空串。

    商品名之间有包含关系（「拖鞋」含「鞋」），所以按触发词长度倒序匹配，
    先命中最长的那一个，避免「帆布鞋」被短词抢先判成别的类。
    """
    lowered = text.lower()
    best_len = 0
    best_cat = ""
    for cat, triggers in CATEGORY_LEXICON.items():
        for t in triggers:
            if _hit(t, lowered) and len(t) > best_len:
                best_len, best_cat = len(t), cat
    if best_cat:
        return best_cat
    for ch, cat in CATEGORY_SINGLE.items():
        if ch in lowered:
            return cat
    return ""


def expand_query(text: str, *, limit: int = MAX_EXPANSIONS) -> str:
    """把口语说法补成知识库里的规范词，返回追加串（不含原句）。

    只做**追加**，不替换原句：改写错了会直接丢信息，
    追加错了最差也只是多几个噪声词，还能被 BM25 的 IDF 压住。
    """
    lowered = (text or "").lower()
    if not lowered:
        return ""

    picked: list[str] = []

    def add(word: str) -> None:
        if word and word not in picked and word not in lowered:
            picked.append(word)

    cat = category_of(lowered)
    if cat:
        add(cat)

    for canonical, variants in SYNONYM_TABLE.items():
        if any(_hit(v, lowered) for v in variants):
            add(canonical)
        if len(picked) >= limit:
            break

    return " ".join(picked[:limit])
