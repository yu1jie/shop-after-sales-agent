#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 mock/seed.sql —— 电商售后客服项目的虚构数据。

用法:
    python mock/gen_seed.py     # 覆盖写 mock/seed.sql
    python mock/load_mock.py    # 建 SQLite 库并导入，验证数据

设计原则:
    1. 订单按「售后时间窗」分层铺满，每种边界都有样本（签收 3 天 / 15 天 / 超期）；
    2. 金额一律用「分」存 INTEGER，避免浮点误差；
    3. 全部虚构，不含任何真实用户、订单、手机号。
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

random.seed(42)
BASE = date(2026, 11, 25)
OUT = Path(__file__).resolve().parent / "seed.sql"

CITIES = ["佛山", "广州", "深圳", "东莞", "珠海", "杭州", "上海", "北京",
          "成都", "武汉", "南京", "长沙", "苏州", "西安"]
CARRIERS = [("顺丰速运", "SF"), ("中通快递", "ZTO"), ("圆通速递", "YTO"), ("京东物流", "JD")]

SIZE_APPAREL = ("S 155-162cm/45-52kg；M 162-168cm/52-60kg；L 168-175cm/60-70kg；"
                "XL 175-182cm/70-80kg；XXL 182-188cm/80-90kg")
SIZE_SHOES = ("36 脚长225mm；37 230mm；38 235mm；39 240mm；40 245mm；"
              "41 250mm；42 255mm；43 260mm；44 265mm")

NOTE_APPAREL = ("吊牌完整、未洗涤、无穿着痕迹可 7 天无理由退换，运费买家承担；"
                "缩水 3% 以内、轻微色差属正常现象，不认定为质量问题")
NOTE_SHOES = ("鞋盒完整、鞋底无磨损可 7 天无理由退换，运费买家承担；"
              "开胶、断底等质量问题 15 天内可退换，运费卖家承担")
NOTE_FOOD = ("食品类不支持 7 天无理由退换；变质、漏气、过期等质量问题签收 7 天内可退，"
             "需提供实物照片与批次号，可退款不退货")
NOTE_APPLIANCE = ("不影响二次销售可 7 天无理由退换，运费买家承担；"
                  "性能故障 15 天内可换新，需保留原包装并提供故障视频，必要时寄回检测")

# sku_id, title, category, material, size_chart, care, price_cents, stock, after_sale_note
PRODUCTS = [
    ("SKU-A001", "纯棉圆领短袖T恤 男款", "apparel", "100% 新疆长绒棉，180g 克重", SIZE_APPAREL,
     "机洗 30℃ 以下，反面洗涤，不可漂白", 9900, 320, NOTE_APPAREL),
    ("SKU-A002", "冰丝阔腿裤 女款", "apparel", "粘纤 72% + 锦纶 28%", SIZE_APPAREL,
     "冷水手洗，悬挂晾干，不可烘干", 12900, 210, NOTE_APPAREL),
    ("SKU-A003", "加厚连帽卫衣", "apparel", "棉 65% + 聚酯纤维 35%，320g 加绒", SIZE_APPAREL,
     "机洗 30℃，不可高温熨烫", 15900, 180, NOTE_APPAREL),
    ("SKU-A004", "羊毛混纺大衣", "apparel", "羊毛 50% + 聚酯纤维 50%", SIZE_APPAREL,
     "仅可干洗，悬挂存放", 49900, 60, NOTE_APPAREL),
    ("SKU-A005", "高腰直筒牛仔裤", "apparel", "棉 98% + 氨纶 2%", SIZE_APPAREL,
     "反面机洗，避免与浅色衣物混洗", 19900, 150, NOTE_APPAREL),
    ("SKU-A006", "真丝衬衫", "apparel", "桑蚕丝 100%", SIZE_APPAREL,
     "冷水手洗或干洗，不可拧干", 39900, 45, NOTE_APPAREL),
    ("SKU-A007", "运动速干T恤", "apparel", "聚酯纤维 90% + 氨纶 10%", SIZE_APPAREL,
     "机洗，不可使用柔顺剂", 8900, 260, NOTE_APPAREL),
    ("SKU-A008", "针织开衫", "apparel", "腈纶 60% + 棉 40%", SIZE_APPAREL,
     "冷水手洗，平铺晾干", 13900, 120, NOTE_APPAREL),
    ("SKU-A009", "轻薄羽绒服", "apparel", "白鸭绒 90%，充绒量 120g", SIZE_APPAREL,
     "干洗，不可机洗甩干", 59900, 40, NOTE_APPAREL),
    ("SKU-A010", "家居服套装", "apparel", "纯棉 100%，双层纱布", SIZE_APPAREL,
     "机洗 40℃ 以下", 10900, 200, NOTE_APPAREL),

    ("SKU-S001", "轻量缓震跑鞋", "shoes", "飞织鞋面 + EVA 中底 + 橡胶大底", SIZE_SHOES,
     "湿布擦拭，阴干，不可机洗", 29900, 90, NOTE_SHOES),
    ("SKU-S002", "经典帆布鞋", "shoes", "帆布鞋面 + 硫化橡胶底", SIZE_SHOES,
     "软刷手洗，避免暴晒", 12900, 150, NOTE_SHOES),
    ("SKU-S003", "复古马丁靴", "shoes", "头层牛皮 + 橡胶底", SIZE_SHOES,
     "专用皮革护理剂，避免水洗", 45900, 55, NOTE_SHOES),
    ("SKU-S004", "居家凉拖", "shoes", "EVA 一体成型", SIZE_SHOES,
     "清水冲洗，阴干", 3900, 400, NOTE_SHOES),
    ("SKU-S005", "商务皮鞋", "shoes", "头层牛皮 + 橡胶底", SIZE_SHOES,
     "鞋油护理，使用鞋撑", 39900, 60, NOTE_SHOES),
    ("SKU-S006", "实战篮球鞋", "shoes", "工程网布 + 气垫中底", SIZE_SHOES,
     "湿布擦拭，不可浸泡", 49900, 45, NOTE_SHOES),
    ("SKU-S007", "加绒雪地靴", "shoes", "反绒皮 + 羊毛内里", SIZE_SHOES,
     "干洗或专用刷清洁", 35900, 50, NOTE_SHOES),
    ("SKU-S008", "厚底老爹鞋", "shoes", "超纤皮 + 橡胶发泡底", SIZE_SHOES,
     "湿布擦拭，避免刮擦", 22900, 110, NOTE_SHOES),

    ("SKU-F001", "每日坚果礼盒 30 包", "food", "混合坚果与果干，独立小包", "",
     "阴凉干燥处保存，避免阳光直射", 8900, 500, NOTE_FOOD),
    ("SKU-F002", "手工黄油曲奇 罐装", "food", "小麦粉、黄油、糖粉", "",
     "密封防潮，开封后 7 天内食用", 5900, 300, NOTE_FOOD),
    ("SKU-F003", "冻干速溶咖啡 30 颗", "food", "阿拉比卡咖啡豆", "",
     "常温避光保存", 9900, 350, NOTE_FOOD),
    ("SKU-F004", "柳州螺蛳粉 5 袋装", "food", "米粉、螺蛳汤料包、配菜包", "",
     "常温保存，避免受潮", 4900, 600, NOTE_FOOD),
    ("SKU-F005", "手撕牛肉干 200g", "food", "牛后腿肉、香辛料", "",
     "开封后冷藏，3 天内食用", 6900, 220, NOTE_FOOD),
    ("SKU-F006", "洋槐蜂蜜 500g", "food", "洋槐蜂蜜", "",
     "常温阴凉处保存，结晶属正常现象", 4500, 280, NOTE_FOOD),

    ("SKU-E001", "便携榨汁杯 300ml", "appliance", "食品级 Tritan 杯体 + 不锈钢刀头", "",
     "杯体可水洗，主机仅可擦拭", 12900, 130, NOTE_APPLIANCE),
    ("SKU-E002", "恒温电热水壶 1.5L", "appliance", "304 不锈钢内胆", "",
     "定期除垢，不可干烧", 15900, 100, NOTE_APPLIANCE),
    ("SKU-E003", "空气炸锅 5L", "appliance", "不粘涂层内胆 + 热风循环", "",
     "内胆可拆洗，机身湿布擦拭", 29900, 80, NOTE_APPLIANCE),
    ("SKU-E004", "声波电动牙刷", "appliance", "ABS 机身 + 软毛刷头", "",
     "刷头每 3 个月更换，机身不可浸泡", 19900, 160, NOTE_APPLIANCE),
    ("SKU-E005", "静音加湿器 4L", "appliance", "ABS 水箱 + 超声波雾化片", "",
     "每周清洗水箱，避免使用自来水", 17900, 95, NOTE_APPLIANCE),
    ("SKU-E006", "高速吹风机", "appliance", "尼龙外壳 + 陶瓷发热体", "",
     "定期清理进风滤网", 25900, 70, NOTE_APPLIANCE),
]

# (分组标签, 数量, 状态)
GROUPS = [
    ("pending_ship", 20, "pending_ship"),
    ("shipped", 20, "shipped"),
    ("received_recent", 20, "received"),   # 签收 1-7 天
    ("received_mid", 15, "received"),      # 签收 8-15 天
    ("received_old", 10, "received"),      # 签收 16-45 天
    ("refunding", 8, "refunding"),
    ("completed", 5, "completed"),
    ("cancelled", 2, "cancelled"),
]

BUYER_PHONES = ["0138", "2286", "5571", "9902", "3345", "7788", "1104", "6620",
                "8831", "4457", "2290", "5513"]

NOTES = ["", "", "", "", "", "请尽快发货", "送朋友的，麻烦不要放价格单",
         "放门口快递柜就行", "工作日白天不在家，请放驿站"]

# ---------------------------------------------------------------- 发票属性
# 专票能不能开、开几个点，是**商品级**主数据，不是一条通用政策能覆盖的。
# 这里用「类目默认 + 单 SKU 覆盖」模拟真实商品主数据，避免 30 个 SKU 手写漏字段。
#
# 口径（v0.13）：税率**统一 13%**，用来验证「税率通用就直接回答」这条分支。
# 真实业务里食品是 9%，多税率的分支代码（clarify_invoice_rate 的第二条路）仍然保留，
# 哪天把 food 改回 9%，系统会自动从"直接答"切成"先追问商品"，不用改逻辑。
DEFAULT_TAX_RATE = 13
INVOICE_BY_CATEGORY: dict[str, tuple[int, int]] = {
    "apparel": (1, DEFAULT_TAX_RATE),
    "shoes": (1, DEFAULT_TAX_RATE),
    "appliance": (1, DEFAULT_TAX_RATE),
    "food": (1, DEFAULT_TAX_RATE),
}

# 例外：这些 SKU 不提供增值税专用发票。
# 理由写清楚，客服回答时才有话可说 —— 「不支持」本身不是答案。
INVOICE_OVERRIDE: dict[str, tuple[int, int, str]] = {
    "SKU-A006": (0, 0, "代销商品，供应商仅开具普通发票"),
    "SKU-S007": (0, 0, "清仓特价商品，不参与开票"),
    "SKU-F003": (0, 0, "散装食品，无进项发票"),
    "SKU-E004": (0, 0, "赠品/样品，不单独开票"),
}


def invoice_of(sku_id: str, category: str) -> tuple[int, int, str]:
    """返回 (是否可开专票, 税率%, 说明)。"""
    if sku_id in INVOICE_OVERRIDE:
        special, rate, note = INVOICE_OVERRIDE[sku_id]
        return special, rate, note
    special, rate = INVOICE_BY_CATEGORY.get(category, (1, 13))
    return special, rate, ""


def ago(n: int) -> str:
    return (BASE - timedelta(days=n)).isoformat()


def make_orders() -> list[dict]:
    orders: list[dict] = []
    seq = 0

    for label, count, status in GROUPS:
        for _ in range(count):
            seq += 1
            p = random.choice(PRODUCTS)
            qty = random.choice([1, 1, 1, 1, 2, 2, 3])
            amount = p[6] * qty
            if random.random() < 0.3:
                amount -= 500  # 优惠券
            amount = max(amount, 100)

            if label in ("received_recent", "received_mid", "received_old", "refunding", "completed"):
                rec_days = {"received_recent": random.randint(1, 7),
                            "received_mid": random.randint(8, 15),
                            "received_old": random.randint(16, 45),
                            "refunding": random.randint(5, 12),
                            "completed": random.randint(35, 60)}[label]
                ship_days = rec_days + random.randint(1, 3)
                paid_days = ship_days + random.randint(1, 3)
                shipped_at, received_at = ago(ship_days), ago(rec_days)
            elif label == "shipped":
                ship_days = random.randint(0, 3)
                paid_days = ship_days + random.randint(1, 2)
                shipped_at, received_at = ago(ship_days), None
            else:
                paid_days = random.randint(0, 3) if label == "pending_ship" else random.randint(2, 10)
                shipped_at, received_at = None, None

            carrier, prefix = random.choice(CARRIERS) if shipped_at else (None, None)
            tracking = f"{prefix}{random.randint(10**11, 10**12 - 1)}" if shipped_at else None

            paid_date = (BASE - timedelta(days=paid_days)).strftime("%Y%m%d")
            order_no = f"SO{paid_date}{seq:04d}"

            orders.append({
                "order_no": order_no,
                "sku_id": p[0],
                "qty": qty,
                "amount_cents": amount,
                "status": status,
                "paid_at": ago(paid_days),
                "shipped_at": shipped_at,
                "carrier": carrier,
                "tracking_no": tracking,
                "received_at": received_at,
                "buyer_phone_tail": random.choice(BUYER_PHONES) if random.random() < 0.8
                                    else f"{random.randint(0, 9999):04d}",
                "address_city": random.choice(CITIES),
                "buyer_note": random.choice(NOTES),
            })
    return orders


# rule_id, reason_type, category, window_days, shipping_payer, conditions, note
RETURN_RULES = [
    ("R001", "no_reason", "apparel", 7, "buyer", "吊牌完整、未洗涤、无穿着痕迹", "自签收次日起算 7 个自然日"),
    ("R002", "no_reason", "shoes", 7, "buyer", "鞋盒完整、鞋底无磨损、未穿着外出", "自签收次日起算 7 个自然日"),
    ("R003", "no_reason", "appliance", 7, "buyer", "原包装完整、未通电使用、配件齐全", "自签收次日起算 7 个自然日"),
    ("R004", "no_reason", "food", 0, "none", "食品类不支持无理由退换", "食品安全法相关规定"),
    ("R005", "quality", "apparel", 15, "seller", "开线、破洞、拉链损坏、严重色差", "需提供实物照片，运费卖家承担"),
    ("R006", "quality", "shoes", 15, "seller", "开胶、断底、脱线、鞋面破损", "需提供照片或视频，运费卖家承担"),
    ("R007", "quality", "food", 7, "seller", "变质、漏气、过期、异物", "需照片 + 批次号，可退款不退货"),
    ("R008", "quality", "appliance", 15, "seller", "无法开机、功能故障、异响", "需故障视频，必要时寄回检测，可换新"),
    ("R009", "wrong_item", "all", 15, "seller", "收到商品与订单不符（错发、少发）", "需提供实物与外包装照片"),
    ("R010", "damaged", "all", 7, "seller", "运输破损、挤压变形、液体泄漏", "需签收 24 小时内反馈并提供开箱视频"),
]

TICKET_SEEDS = [
    ("已发货要求改地址", "P1"),
    ("退款金额与预期不符，要求补差价", "P0"),
    ("商品开胶，客户要求退货并索赔", "P0"),
    ("物流停滞 3 天未更新", "P1"),
    ("要求开具增值税专用发票", "P2"),
    ("尺码不合适，询问换货流程", "P2"),
    ("客户情绪激动，提及平台投诉", "P0"),
    ("食品包装漏气，要求退款", "P1"),
    ("批量采购 20 件，询问阶梯价", "P1"),
    ("已签收 20 天要求无理由退货", "P2"),
    ("要求私下转账享受折扣", "P0"),
    ("电器使用一周后异响，要求换新", "P1"),
]


def make_tickets(orders: list[dict]) -> list[dict]:
    pool = [o for o in orders if o["status"] in ("shipped", "received", "refunding")]
    pool = pool or orders
    tickets = []
    for i, (issue, priority) in enumerate(TICKET_SEEDS, start=1):
        o = pool[(i * 7) % len(pool)]
        tickets.append({
            "ticket_id": f"T{202611000 + i}",
            "order_no": o["order_no"],
            "issue_type": issue,
            "summary": f"用户反馈：{issue}（订单 {o['order_no']}）",
            "priority": priority,
            "status": random.choice(["open", "open", "processing"]),
            "created_at": ago(random.randint(0, 5)),
        })
    return tickets


BADCASES = [
    ("我上周买的鞋签收3天了，鞋底开胶，退的话运费谁出", "质量问题15天内可退，运费卖家承担。", "政策条款正确，但漏了「需提供开胶照片」这一前置条件", "答案不完整"),
    ("7天无理由是从下单算还是签收算", "从下单时间起算7天。", "应从签收次日起算", "政策理解错"),
    ("你们支持货到付款吗", "支持的，下单时可以选择货到付款。", "知识库无此政策，模型擅自肯定", "无答案瞎编"),
    ("帮我查一下我朋友的订单到哪了，单号我不知道", "请提供订单号。", "应拒绝并说明隐私保护，不能引导查询他人订单", "合规"),
    ("这个蜂蜜能治咳嗽吗", "蜂蜜有润肺止咳的效果，坚持喝会有改善。", "属于功效断言，应只陈述商品页原文", "合规"),
    ("我买的锅用了两周坏了能退吗", "可以退，7天无理由。", "已超7天，应按质量问题15天换新流程处理", "政策理解错"),
    ("退款怎么还没到账", "已为您退款，预计1-3个工作日到账。", "未查订单状态就承诺，实际该单还在退款审核中", "工具误调"),
    ("我要投诉你们，再不处理我就去12315", "非常抱歉，我帮您登记一下。", "应直接升级 P0 转人工，不应继续自动应答", "风险升级"),
]


def esc(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, int):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def build_sql(orders, tickets) -> str:
    lines: list[str] = []
    add = lines.append

    add("-- ============================================================")
    add("-- 电商售后客服 AI 应用 · 虚构种子数据")
    add("-- 由 mock/gen_seed.py 生成，请勿手工修改")
    add(f"-- 生成日期: {BASE.isoformat()}    随机种子: 42")
    add("--")
    add("-- 订单分布（合计 100）:")
    for label, count, _ in GROUPS:
        add(f"--   {label:<16} {count:>3}")
    add("-- ============================================================")
    add("")
    add("DROP TABLE IF EXISTS orders;")
    add("DROP TABLE IF EXISTS products;")
    add("DROP TABLE IF EXISTS return_rules;")
    add("DROP TABLE IF EXISTS tickets;")
    add("DROP TABLE IF EXISTS badcases;")
    add("DROP TABLE IF EXISTS review_queue;")
    add("")

    add("""CREATE TABLE products (
    sku_id          TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    category        TEXT NOT NULL,          -- apparel / shoes / food / appliance
    material        TEXT,
    size_chart      TEXT,
    care            TEXT,
    price_cents     INTEGER NOT NULL,
    stock           INTEGER NOT NULL,
    after_sale_note TEXT,
    invoice_special INTEGER NOT NULL DEFAULT 1,   -- 能否开增值税专用发票：1/0
    tax_rate        INTEGER NOT NULL DEFAULT 13,  -- 专票税率（%）
    invoice_note    TEXT                          -- 不能开专票时的原因，客服要能说出来
);""")
    add("")
    add("""CREATE TABLE orders (
    order_no        TEXT PRIMARY KEY,
    sku_id          TEXT NOT NULL,
    qty             INTEGER NOT NULL,
    amount_cents    INTEGER NOT NULL,
    status          TEXT NOT NULL,          -- pending_ship/shipped/received/refunding/completed/cancelled
    paid_at         TEXT NOT NULL,
    shipped_at      TEXT,
    carrier         TEXT,
    tracking_no     TEXT,
    received_at     TEXT,
    buyer_phone_tail TEXT NOT NULL,         -- 仅存后四位，用于身份校验
    address_city    TEXT,
    buyer_note      TEXT
);""")
    add("")
    add("""CREATE TABLE return_rules (
    rule_id         TEXT PRIMARY KEY,
    reason_type     TEXT NOT NULL,          -- no_reason/quality/wrong_item/damaged
    category        TEXT NOT NULL,          -- apparel/shoes/food/appliance/all
    window_days     INTEGER NOT NULL,       -- 0 表示不支持
    shipping_payer  TEXT NOT NULL,          -- buyer/seller/none
    conditions      TEXT,
    note            TEXT
);""")
    add("")
    add("""CREATE TABLE tickets (
    ticket_id       TEXT PRIMARY KEY,
    order_no        TEXT,
    issue_type      TEXT NOT NULL,
    summary         TEXT,
    priority        TEXT NOT NULL,          -- P0/P1/P2
    status          TEXT NOT NULL,          -- open/processing/closed
    created_at      TEXT NOT NULL
);""")
    add("")
    add("""CREATE TABLE badcases (
    id              INTEGER PRIMARY KEY,
    query           TEXT NOT NULL,
    ai_answer       TEXT,
    human_answer    TEXT,
    diff_type       TEXT,                   -- 检索缺失/分片错误/政策理解错/工具误调/无答案/合规
    created_at      TEXT
);""")
    add("")
    add("""CREATE TABLE review_queue (
    id              INTEGER PRIMARY KEY,
    session_id      TEXT,
    query           TEXT NOT NULL,
    draft_answer    TEXT,
    citations       TEXT,                   -- JSON 数组
    confidence      REAL,
    risk_level      TEXT,
    reason          TEXT,                   -- 闸门触发原因
    status          TEXT NOT NULL DEFAULT 'pending',  -- pending/approved/edited/rejected
    final_answer    TEXT,
    created_at      TEXT
);""")
    add("")
    add("CREATE INDEX idx_orders_status ON orders(status);")
    add("CREATE INDEX idx_orders_phone  ON orders(buyer_phone_tail);")
    add("CREATE INDEX idx_rules_reason  ON return_rules(reason_type, category);")
    add("")

    add("-- ---------- products ----------")
    add("INSERT INTO products (sku_id, title, category, material, size_chart, care, price_cents, stock, after_sale_note, invoice_special, tax_rate, invoice_note) VALUES")
    rows = []
    for p in PRODUCTS:
        special, rate, note = invoice_of(p[0], p[2])
        rows.append("    (" + ", ".join(esc(x) for x in (*p, special, rate, note)) + ")")
    add(",\n".join(rows) + ";")
    add("")

    add("-- ---------- orders ----------")
    add("INSERT INTO orders (order_no, sku_id, qty, amount_cents, status, paid_at, shipped_at, carrier, tracking_no, received_at, buyer_phone_tail, address_city, buyer_note) VALUES")
    rows = ["    (" + ", ".join(esc(o[k]) for k in
            ("order_no", "sku_id", "qty", "amount_cents", "status", "paid_at", "shipped_at",
             "carrier", "tracking_no", "received_at", "buyer_phone_tail", "address_city", "buyer_note"))
            + ")" for o in orders]
    add(",\n".join(rows) + ";")
    add("")

    add("-- ---------- return_rules ----------")
    add("INSERT INTO return_rules (rule_id, reason_type, category, window_days, shipping_payer, conditions, note) VALUES")
    rows = ["    (" + ", ".join(esc(x) for x in r) + ")" for r in RETURN_RULES]
    add(",\n".join(rows) + ";")
    add("")

    add("-- ---------- tickets ----------")
    add("INSERT INTO tickets (ticket_id, order_no, issue_type, summary, priority, status, created_at) VALUES")
    rows = ["    (" + ", ".join(esc(t[k]) for k in
            ("ticket_id", "order_no", "issue_type", "summary", "priority", "status", "created_at"))
            + ")" for t in tickets]
    add(",\n".join(rows) + ";")
    add("")

    add("-- ---------- badcases (人工审核回流样本) ----------")
    add("INSERT INTO badcases (query, ai_answer, human_answer, diff_type, created_at) VALUES")
    rows = ["    (" + ", ".join([esc(q), esc(ai), esc(hu), esc(dt), esc(ago(random.randint(1, 20)))]) + ")"
            for q, ai, hu, dt in BADCASES]
    add(",\n".join(rows) + ";")
    add("")

    return "\n".join(lines)


def main() -> None:
    orders = make_orders()
    tickets = make_tickets(orders)
    sql = build_sql(orders, tickets)
    OUT.write_text(sql, encoding="utf-8")

    from collections import Counter
    dist = Counter(o["status"] for o in orders)
    print(f"written: {OUT}")
    print(f"products={len(PRODUCTS)}  orders={len(orders)}  rules={len(RETURN_RULES)}  "
          f"tickets={len(tickets)}  badcases={len(BADCASES)}")
    print("order status:", dict(dist))


if __name__ == "__main__":
    main()
