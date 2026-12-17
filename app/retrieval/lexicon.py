"""客服场景的同义词表与类目词典（追加式扩展，不改写原句）。"""
from __future__ import annotations

MAX_EXPANSIONS = 6

CATEGORY_LEXICON: dict[str, tuple[str, ...]] = {
    "服饰": ("t恤", "短袖", "阔腿裤", "卫衣", "大衣", "牛仔裤", "衬衫",
             "针织开衫", "开衫", "羽绒服", "家居服", "衣服", "上衣", "外套"),
    "鞋靴": ("跑鞋", "帆布鞋", "马丁靴", "凉拖", "拖鞋", "皮鞋",
             "篮球鞋", "雪地靴", "老爹鞋", "运动鞋", "鞋"),
    "食品": ("坚果", "曲奇", "咖啡", "螺蛳粉", "牛肉干", "蜂蜜", "食品", "零食", "吃的"),
    "小家电": ("榨汁杯", "热水壶", "电水壶", "炸锅", "牙刷",
               "加湿器", "吹风机", "电器", "小家电", "家电"),
}

CATEGORY_SINGLE: dict[str, str] = {
    "鞋": "鞋靴", "靴": "鞋靴",
    "衣": "服饰", "裤": "服饰", "裙": "服饰", "袜": "服饰",
}

# 规范词 -> 用户可能说的各种版本；规范词必须在知识库里真实出现
SYNONYM_TABLE: dict[str, tuple[str, ...]] = {
    "质量问题": ("开胶", "脱胶", "断底", "脱线", "开线", "走线", "破洞",
                 "破损", "破了", "烂了", "掉色", "褪色", "色差", "起球",
                 "变形", "拉链坏", "无法开机", "开不了机", "不能开机",
                 "没反应", "不工作", "不转", "异响", "噪音", "漏气", "漏液",
                 "变质", "过期", "发霉", "异味",
                 "东西坏了", "坏了", "用不了", "没法用"),
    "退换": ("退货", "退款", "退换", "退回去", "退回来", "换货", "换新", "调换", "退货款", "退换货"),
    "尺码": ("鞋码", "码数", "尺寸", "大小", "号数"),
    "运费": ("邮费", "快递费", "邮寄费", "运费", "运费钱"),
    "运费承担": ("包邮", "运费谁出", "运费谁付", "运费谁承担"),
    "合作快递": ("什么快递", "发什么快递", "哪家快递", "顺丰", "发顺丰", "选顺丰"),
    "物流": ("快递", "运单", "单号", "到哪了", "配送", "派送", "物流"),
    "发货": ("发出", "出库", "寄出", "什么时候发"),
    "改地址": ("换地址", "地址写错", "改收货地址", "改地址"),
    "发票": ("开票", "报销", "发票", "专票", "普票", "增值税"),
    "优惠": ("打折", "降价", "满减", "优惠券", "便宜", "少点", "便宜点", "便易"),
    "物流停滞": ("卡住", "卡在", "不动了", "没动", "不更新", "没更新", "停在", "一直不动"),
    "增值税专用发票": ("专票", "专用发票", "17个点", "17 个点", "税点"),
    "价格保护": ("保价", "补差价", "差价", "买贵了", "降价了"),
    "服务时间": ("下班", "几点上班", "上班时间", "工作时间", "几点有人", "人工时间"),
    "签收": ("验收", "当面验", "看货", "签收注意"),
    "个人护理用品": ("化妆品", "护肤品", "面膜", "洗面奶", "口红"),
    "优惠券": ("券退", "券能", "退了券", "代金券", "券过期"),
}

# 词典已知的口语说法，OOV 判定时不算生词
KNOWN_VARIANTS: frozenset[str] = frozenset(
    v.lower() for variants in SYNONYM_TABLE.values() for v in variants
) | frozenset(t.lower() for ts in CATEGORY_LEXICON.values() for t in ts)

def _hit(trigger: str, text: str) -> bool:
    return len(trigger) >= 2 and trigger in text

def category_of(text: str) -> str:
    """认出商品类目（中文类目词）；按触发词最长优先。"""
    lowered = text.lower()
    best = max(
        ((len(t), cat) for cat, triggers in CATEGORY_LEXICON.items()
         for t in triggers if _hit(t, lowered)),
        default=(0, ""),
    )
    if best[0]:
        return best[1]
    for ch, cat in CATEGORY_SINGLE.items():
        if ch in lowered:
            return cat
    return ""

def expand_query(text: str, *, limit: int = MAX_EXPANSIONS) -> str:
    """把口语说法补成知识库规范词，返回追加串（不含原句）。"""
    lowered = (text or "").lower()
    if not lowered:
        return ""
    picked: list[str] = []

    def add(word: str) -> None:
        if word and word not in picked and word not in lowered:
            picked.append(word)

    if cat := category_of(lowered):
        add(cat)
    for canonical, variants in SYNONYM_TABLE.items():
        if any(_hit(v, lowered) for v in variants):
            add(canonical)
        if len(picked) >= limit:
            break
    return " ".join(picked[:limit])
