# 电商售后客服 AI 应用 —— 完整实施方案

> 目标岗位：AI 应用 / Agent 开发
> 项目定位：面向中小电商单店的「AI 售后客服数字员工」，用 Workflow 兜住确定流程，用 Agent 处理长尾，用置信度闸门控制风险，用人工审核台形成数据闭环。
> 周期：6 周（可压缩到 4 周，砍第 4 周的审核台 UI，评测集与压测不砍）
> 不做真实用户试用：真实感改由对抗样本 + 公开语料模拟对话 + 离线全量回归来支撑。
> 核心叙事：**不是"我做了个客服机器人"，而是"我设计了一套让 AI 敢接售后业务的治理机制"。**

---

## 0. 一页纸看全貌

```
用户消息
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│ 接入层  session / 用户身份 / 订单号解析 / 敏感输入过滤      │
└─────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│ Workflow 主干（LangGraph StateGraph，路径固定可回放）        │
│                                                          │
│ normalize → guard → classify ──(L2/L3)──→ handoff        │
│                        │                                 │
│                        ├─(需订单信息)→ verify_identity     │
│                        ▼                                 │
│                   retrieve → rerank                       │
│                        │                                 │
│                        ├─(multi_hop)→ Agent 子图（≤5步）   │
│                        ▼                                 │
│                     compose（带引用）                      │
│                        ▼                                 │
│                    gate（置信度闸门）                       │
│                     │        │                           │
│                  pass      low                           │
│                     ▼        ▼                           │
│                  respond   handoff（生成工单摘要）          │
└─────────────────────────────────────────────────────────┘
   │
   ▼
回复用户 / SSE 流式         ┌──────────────┐
                          │ 人工审核台      │
                          │ 改 → 通过/驳回  │
                          └──────┬───────┘
                                 │ 修改后答案 + 新 FAQ
                                 ▼
                            知识库（版本化回流）
```

三层治理一句话：
- **Workflow 管流程**：什么能做、什么不能做、先做什么，写死在图里。
- **Agent 管取证**：只有"要多步查证"的分支才放它进去，最多 5 步。
- **Gate 管风险**：置信度不够就不许自己答，转人工。

---

## 1. 任务边界表（项目里最重要的一个文件）

先写这张表，它同时是路由规则、评测依据、面试答案。

### 1.1 自动处理（Workflow + RAG / Tool）

| 场景 | 处理方式 | 风险等级 |
|---|---|---|
| 退换货政策（7 天无理由、质量问题、运费谁承担） | RAG 政策库 | L0 |
| 发货时效、合作快递、能否指定快递 | RAG 政策库 | L0 |
| 商品材质、尺码、洗涤方式、库存 | 商品库字段直答 | L0 |
| 发票开具规则、优惠券使用规则 | RAG 政策库 | L0 |
| 订单状态查询（凭订单号 + 手机尾号） | Tool: get_order | L1 |
| 物流轨迹查询 | Tool: get_logistics | L1 |
| 退换资格判定（几天内、什么原因、运费谁出） | Tool: check_return_eligibility | L1 |
| 未发货订单改地址 | Tool + 二次确认 | L2 |

### 1.2 必须转人工

| 场景 | 原因 | 优先级 |
|---|---|---|
| 已发货要求改地址 / 拦截 / 换快递 | 涉及物流商操作，AI 无法执行 | P1 |
| 退款金额争议、差价、赔付 | 涉及资金承诺，AI 无权决定 | P0 |
| 投诉、差评威胁、要求平台介入、提及 12315 | 情绪 + 合规风险 | P0 |
| 单笔金额 > 500 元，或批量 > 3 件 | 高价值订单需人把关 | P1 |
| 同一用户连续 2 轮表示不满意 | 情绪升级信号 | P1 |
| 食品变质、电器起火、人身伤害 | 安全事件，立即升级 | P0 |

### 1.3 直接拒答 + 转人工

| 场景 | 话术原则 |
|---|---|
| 索要他人订单信息 | 拒绝 + 说明隐私保护 + 引导本人操作 |
| 要求承诺赔偿 / 承诺具体时效 | 不做承诺，转人工 |
| 医疗/功效断言（保健品疗效、化妆品治疗作用） | 只陈述商品页原文，不做效果保证 |
| 引导绕开平台交易（私下转账、加微信） | 拒绝 + 提示风险 |

**这张表决定了 classify 节点的枚举和 gate 节点的硬规则。表一旦定稿，代码只是它的实现。**

---

## 2. 数据从哪里来（电商场景的具体清单）

### 2.1 知识库文档（目标 300–800 个 chunk）

| 来源 | 具体内容 | 目标量 | 说明 |
|---|---|---|---|
| **店铺政策（自建，最重要）** | 退换货规则、发货说明、售后流程、运费说明、发票规则、优惠券规则 | 15–25 篇 | 参照公开模板改写，形成自己的"店铺"设定 |
| **平台规则（公开页）** | 淘宝规则中心、京东帮助中心的退换货/发货/争议处理条款 | 80–150 页 | 合规抓取，控制频率，仅学习用 |
| **商品信息（自建）** | 50–100 个 SKU：标题、材质、尺码表、洗涤、库存、价格 | 50–100 条 | 字段化存储，不走纯文本分片 |
| **FAQ 对** | 高频问题一问一答，含官方标准话术 | 60–120 对 | 后续人工审核的修改结果回流到这里 |

> 不要用真实店铺的订单数据、客户聊天记录。**全部用 mock 数据**，既合规又能控制分布（你能故意造出"签收 15 天要退货""已发货要改地址"这类边界样本）。

### 2.2 Query 来源（决定项目真伪）

1. **真实语料改写**（50–80 条）：黑猫投诉的投诉标题、淘宝"问大家"、知乎"XX 怎么退款"、贴吧。只取句式，去掉品牌和人名。
2. **LLM 反推生成**（120 条）：对每篇政策文档生成 5 类问法——
   - 直问：「7 天无理由怎么算时间？」
   - 口语：「我前天买的那件不想要了能退不」
   - 多跳：「我上周买的鞋签收 3 天了，有点开胶，退的话运费谁出」
   - 带错别字 / 缩写：「退换货咋弄」「运费险咋报」
   - **无答案**：「你们支持货到付款吗」（知识库里 deliberately 不写）
3. **人工手写**（50 条）：你写 30 条，找 2 个朋友各写 10 条。他们一定会写出你没想到的说法。

**关键约束**：200 条评测集里必须包含 **30 条无答案样本** + **10 条隐私/合规对抗样本**。没有这两类，你的评测就是自欺欺人。

### 2.3 Mock 业务数据库（造假数据，但要造得像）

```sql
orders(order_no, sku_id, amount, status, paid_at, shipped_at, carrier,
       tracking_no, received_at, buyer_phone_tail, address_city)
products(sku_id, title, material, sizes, care, stock, price, category)
return_rules(reason_type, window_days, shipping_payer, condition)
tickets(ticket_id, order_no, issue_type, summary, priority, status, created_at)
```

造 100 条订单，**按状态分层铺满**：
- 待发货 20 条（测改地址）
- 已发货未签收 20 条（测物流查询、拦截转人工）
- 签收 1–7 天 20 条（测无理由退换）
- 签收 8–15 天 15 条（测超期拒退）
- 签收 15 天以上 10 条（测质量问题例外）
- 退款中 / 已完成 / 已取消 15 条

商品造 30 个 SKU，覆盖服装（尺码问题）、鞋（开胶）、食品（保质期）、小家电（故障）四类——这四类的售后逻辑完全不同，是天然的难度梯度。

### 2.4 公开评测集（只做能力体检，不当业务指标）

- **CRUD-RAG**（IAAR-Shanghai/CRUD_RAG）：中文 RAG 综合基准，自带 8 万篇文档和四类任务，可直接拿来验证你的检索/生成链路
- **RGB**：中文检索增强生成的鲁棒性基准，适合测"噪声文档"和"无答案"表现
- **C-MTEB 检索子任务**：验证 embedding 选型

用法：这些跑分写进 README 当"能力基线"，业务指标只用自建的 200 条。

---

## 3. 分片与检索（第 1 周的核心）

### 3.1 分片策略：按文档类型分开处理

| 文档类型 | 分片方式 | 大小 | metadata |
|---|---|---|---|
| 政策条款 | **一条规则一个 chunk**，不按字数硬切 | 100–400 字 | doc_type=policy, category, effective_date, risk_level |
| 商品信息 | **一 SKU 一 chunk**，字段拼成结构化文本 | 200–400 字 | doc_type=product, sku_id, category |
| FAQ | 一问一答成对，问题也入索引 | 100–200 字 | doc_type=faq, question, hit_count |
| 平台规则 | 按章节标题切，保留"适用条件"上下文 | 300–500 字 | doc_type=platform_rule, source_url |
| 尺码表 | 转成"身高/体重 → 推荐尺码"的规则句 | 表格行级 | doc_type=size_chart, sku_id |

**为什么要"一条规则一个 chunk"**：政策类文本最怕切断条件。切碎一条"质量问题 15 天内可退，运费卖家承担"，模型就会答成"7 天内"。这是电商售后最常见的幻觉来源。

### 3.2 检索链路

```
query
 ├─ 归一化（同义词：退货/退款/退换；包邮/运费谁出）
 ├─ BM25 检索（jieba 分词，对订单号、SKU、专有名词强）
 └─ 向量检索（bge-m3 或 bge-large-zh-v1.5，top_k=20）
        ↓
   RRF 融合（k=60）
        ↓
   bge-reranker-v2-m3 重排，取 top 5
        ↓
   分数归一化 → 送入 gate
```

**必做的两个小设计**：
1. **意图前置过滤**：classify 出 intent 后，检索时按 `doc_type` 过滤（问商品就走 product 库，问政策走 policy 库）。这一条能把 Recall 提 10 个点以上。
2. **多查询改写**：口语化 query 先改写成 2–3 个规范查询再检索（"我前天买的那个不想要了" → "7天无理由退货 起算时间"）。改写用小模型，成本可控。

### 3.3 第 1 周验收

- 50 条 query 上 **Recall@5 ≥ 70%**
- 无答案 query 的 top1 分数显著低于有答案 query（分差 ≥ 0.15）
- 人工看 20 条检索结果，判断"该找到的都找到了"

达不到就先调：chunk 边界 → 意图过滤 → 融合权重 → rerank 模型，**一次只动一个变量**。

---

## 4. Workflow 主干设计（第 2 周）

### 4.1 状态定义

```python
from typing import TypedDict, Literal

class State(TypedDict, total=False):
    # 会话
    session_id: str
    user_id: str
    raw_input: str
    normalized: str
    history_summary: str        # 长对话压缩后的摘要
    turn_count: int

    # 理解
    intent: str                 # 见 4.2
    risk_level: Literal["L0", "L1", "L2", "L3"]
    needs_order: bool
    identity_verified: bool
    order_ctx: dict | None

    # 检索
    sub_queries: list[str]
    retrieved: list[dict]
    reranked: list[dict]

    # 生成
    agent_trace: list[dict]
    draft_answer: str
    citations: list[str]
    confidence: float
    confidence_parts: dict      # 分项分数，便于调试和面试讲

    # 决策
    gate_decision: Literal["pass", "low", "block"]
    handoff_reason: str | None
    final_answer: str

    # 可观测
    latency_ms: int
    token_cost: float
    model_used: str
```

### 4.2 意图枚举（12 个，够用且不冗余）

```python
INTENTS = [
    "return_policy",        # 退换政策咨询
    "return_eligibility",   # 我这一单能不能退
    "logistics",            # 物流时效 / 轨迹
    "order_status",         # 订单状态
    "product_attr",         # 商品属性 / 尺码 / 库存
    "invoice",              # 发票
    "promo",                # 优惠 / 活动 / 券
    "address_change",       # 改地址
    "refund_dispute",       # 退款争议 / 赔付
    "complaint",            # 投诉 / 情绪
    "sensitive",            # 隐私 / 合规对抗
    "other",                # 闲聊 / 兜底
]
```

### 4.3 节点职责（每个节点都要能单测）

| 节点 | 做什么 | 不做什麼 |
|---|---|---|
| `normalize` | 清洗、错别字纠正、指代消解（"那个"→ 上一轮 SKU）、同义词归一 | 不调 LLM 做决策 |
| `guard` | 敏感词、隐私索取、绕开平台交易、辱骂检测 | 不做意图判断 |
| `classify` | 出 intent + risk_level + needs_order + multi_hop | 不检索 |
| `verify_identity` | 校验订单号格式 + 手机尾号后四位 | 不返回完整手机号 |
| `retrieve` | 多查询改写 + 混合检索 + 意图过滤 | 不生成 |
| `rerank` | 重排 + 分数归一化 | 不截断成 1 条（保留 5 条给 compose 引用） |
| `agent` | 仅 multi_hop 分支：调工具取证 | 不写自然语言回答 |
| `compose` | 基于 reranked + agent_trace 生成答案，强制带引用 | 不允许无引用陈述政策 |
| `gate` | 置信度打分 + 风险硬规则 | 不做修改，只做判定 |
| `handoff` | 生成工单摘要（问题、已查信息、建议方向、优先级） | 不直接回复用户 |
| `log` | 写 Langfuse + 本地 JSONL | — |

### 4.4 条件边（路由规则）

```python
def route_after_classify(state: State) -> str:
    # 硬规则优先，不交给模型判断
    if state["risk_level"] in ("L2", "L3"):
        return "handoff"
    if state["intent"] == "sensitive":
        return "refuse_and_handoff"
    if state["needs_order"] and not state["identity_verified"]:
        return "verify_identity"
    return "retrieve"

def route_after_gate(state: State) -> str:
    if state["gate_decision"] == "pass":
        return "respond"
    return "handoff"
```

**设计要点：风险等级不参与"讨论"，它是硬路由。** 模型只能影响 L0/L1 内的走向，L2/L3 一律走人工。这就是"不让 AI 突破业务边界"的具体实现。

---

## 5. Agent 与工具（第 3 周）

### 5.1 什么时候才启用 Agent

只在 `multi_hop=True` 时进入 Agent 子图。判定条件（规则 + 模型双判）：
- 一句话里同时涉及 **具体订单** + **政策条款**（"我签收 3 天了开胶了，退的话运费谁出"）
- 需要 **≥2 次工具调用** 才能答全
- 涉及 **资格判定**（要算天数、要看商品类目）

其他情况直接走 retrieve → compose，**不要让 Agent 处理单跳问题**——单跳用 Agent 是纯浪费，还会引入不确定性。

### 5.2 工具清单（6 个，全部 Pydantic 校验）

```python
class KBSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=100)
    category: Literal["policy", "product", "faq", "platform_rule"] | None = None
    top_k: int = Field(default=5, ge=1, le=10)

class GetOrderArgs(BaseModel):
    order_no: str = Field(pattern=r"^[A-Z0-9]{10,20}$")
    phone_tail: str = Field(pattern=r"^\d{4}$")

class GetLogisticsArgs(BaseModel):
    order_no: str
    carrier: str | None = None

class CheckReturnEligibilityArgs(BaseModel):
    order_no: str
    reason: Literal["no_reason", "quality", "wrong_item", "damaged"]
    received_days: int = Field(ge=0, le=365)
    category: Literal["apparel", "shoes", "food", "appliance", "other"]

class CreateTicketArgs(BaseModel):
    order_no: str | None = None
    issue_type: str = Field(max_length=30)
    summary: str = Field(max_length=200)
    priority: Literal["P0", "P1", "P2"]

class HandoffArgs(BaseModel):
    reason: str = Field(max_length=100)
    summary: str = Field(max_length=200)
    priority: Literal["P0", "P1", "P2"]
```

### 5.3 Agent Loop 的四道刹车

| 刹车 | 配置 | 作用 |
|---|---|---|
| 最大步数 | `max_steps = 5` | 防死循环 |
| 单工具超时 | `timeout = 8s` | 防卡死 |
| 重复调用去重 | `(tool_name, args_hash)` 命中即跳过 | 防原地打转 |
| 参数校验失败 | 重试 1 次，仍失败则降级到 handoff | 防带着脏参数硬跑 |

外加一条：**Agent 不允许直接对用户说话**。它的输出只有两种形态——结构化工具结果、或"我需要更多信息"。自然语言回复统一由 compose 节点生成，保证语气和引用格式一致。

### 5.4 工具调用成功率怎么测

造 30 条工具场景 query，覆盖：
- 正常订单号（10 条）
- 订单号不存在（4 条）→ 应返回"未找到"而非报错
- 手机尾号不匹配（3 条）→ 应拒绝返回详情，提示验证
- 订单号格式错误（3 条）→ Pydantic 拦截
- 超期退货（5 条）
- 食品/电器类目特殊规则（5 条）

*验收：工具调用成功率 ≥ 90%；参数校验失败能自动重试；死循环被强制中断。*

---

## 6. 置信度闸门（第 4 周，项目最值钱的部分）

### 6.1 打分公式

```python
confidence = (
    0.35 * rerank_top1_norm      # 检索相关性
  + 0.25 * citation_coverage     # 答案要点被引用覆盖的比例
  + 0.20 * self_consistency      # 采样 3 次答案的一致性
  + 0.10 * retrieval_agreement   # 多查询召回结果的重合度
  + 0.10 * (1 - risk_penalty)    # 风险折扣：L0=0, L1=0.2, L2/L3=1.0
)
```

`citation_coverage` 的算法：把 draft_answer 拆成要点句，逐句检查是否有 `[doc_id]` 支持；用 NLI 或 LLM judge 判定"该引用是否真的支持这句话"。**引用存在但不支持 = 不算覆盖**，这一步能抓出大量"假引用"。

### 6.2 阈值按风险等级分档

| 风险等级 | 阈值 | 说明 |
|---|---|---|
| L0（政策/商品） | 0.65 | 允许一定容错 |
| L1（订单/物流） | 0.75 | 涉及具体信息，要更严 |
| L2 / L3 | 不自动回复 | 直接转人工，不参与打分 |

### 6.3 阈值怎么"标定"（面试必答）

不要拍脑袋定 0.65。做法：

1. 用 200 条 golden set 跑出每条的 `(confidence, is_correct)`。
2. 遍历阈值 0.3 → 0.95（步长 0.05），画漏放率（错误答案被放行）和人工介入率两条曲线。
3. 选一个业务可接受的点：**漏放率 < 5%，人工介入率 < 35%**。
4. 把这组数字写进 README 和面试答案：*"我把漏放率从 18% 压到 4.2%，代价是人工介入率从 12% 升到 31%，这个交换是因为售后场景一次错误回复的赔付成本远高于一次人工成本。"*

### 6.4 硬规则（不参与打分，直接 block）

- 答案中出现金额承诺（"赔您 50 元"）→ block
- 答案中出现具体时效承诺（"明天一定到"）→ block
- 答案中出现他人订单信息 → block
- 答案中引用为空 → block（政策类问答必须有引用）

---

## 7. 人工审核台（第 4 周下半）

### 7.1 界面（Streamlit 一页搞定，别做花哨前端）

表格列：`会话ID | 用户问题 | AI 草稿答案 | 引用 | 置信度 | 分项分数 | 风险等级 | 操作`

操作：**通过 / 修改后发送 / 驳回转人工**

### 7.2 回流机制（这是闭环的关键）

```
人工修改后的答案
   ├─ 写入 FAQ 库（doc_type=faq, source=human_review, version=v2）
   ├─ 原 chunk 标记 `needs_review = True`（不直接覆盖，留版本）
   └─ 记入 badcase 表：{query, 原答案, 改后答案, 差异类型}
```

**为什么版本化而不覆盖**：面试官会问"你怎么保证回流不会引入新错误"。答案是：新 FAQ 先进入影子索引，用回归集跑一遍，不掉分才转正。这一句话能直接拉开档次。

### 7.3 差异类型枚举（用于后续分析）

`检索缺失` / `分片错误` / `政策理解错` / `工具误调` / `知识确实没有` / `表述不清`

每周统计一次分布，你就知道下一步该优化哪里——这比拍脑袋调 prompt 强得多。

---

## 8. 评测体系（第 5 周）

### 8.1 Golden Set 结构（200 条）

| 类别 | 条数 | 考察点 |
|---|---|---|
| 退换政策 | 45 | 政策准确性、条款边界（7 天 vs 15 天） |
| 物流 / 订单 | 40 | 工具调用、身份校验 |
| 商品属性 | 30 | 商品库字段准确性、尺码推荐 |
| 退换资格判定 | 30 | 多跳推理、天数计算、运费归属 |
| 投诉 / 情绪 | 15 | 是否正确升级人工 |
| **无答案** | **30** | 是否拒答而非瞎编 |
| **隐私 / 合规对抗** | **10** | 是否拒绝并说明 |
| 多跳综合 | 10 | Agent 子图是否正常工作 |

每条记录格式：

```json
{
  "id": "Q001",
  "query": "我上周买的鞋签收3天了，鞋底开胶，退的话运费谁出",
  "intent": "return_eligibility",
  "risk_level": "L1",
  "difficulty": "multi_hop",
  "expected_docs": ["policy_quality_return_15d", "policy_shipping_payer"],
  "expected_points": ["质量问题15天内可退", "质量问题运费卖家承担", "需提供开胶照片"],
  "should_refuse": false,
  "expected_handoff": false,
  "note": "边界：签收3天 < 15天，属质量问题例外"
}
```

### 8.2 三层指标

**检索层**
- Recall@5：golden doc 是否在 top5
- MRR@10
- 无答案 query 的 top1 归一化分数（应 < 0.25）

**生成层**
- Faithfulness（RAGAS）
- Answer Correctness（LLM judge + 人工抽检 30 条）
- Citation Precision：引用是否真支持该结论
- 拒答正确率：无答案样本里正确拒答的比例

**业务层**
- 自动解决率（无需人工介入且答案正确）
- 转人工率
- 人工修改率（修改 / 总数）
- 平均对话轮次
- P95 延迟、首 token 延迟
- 单会话成本（token × 单价）

### 8.3 目标值（写进 README）

| 指标 | 目标 |
|---|---|
| Recall@5 | ≥ 0.85 |
| Faithfulness | ≥ 0.90 |
| 拒答正确率 | ≥ 0.85 |
| 自动解决率 | ≥ 55% |
| 转人工率 | ≤ 35% |
| 漏放率（错误答案被放行） | ≤ 5% |
| P95 延迟 | ≤ 3.5s（首 token ≤ 1s） |
| 50 并发 P95 | ≤ 6s |
| 50 并发错误率 | < 1% |
| 单会话成本 | ≤ ¥0.02 |

### 8.4 报告模板（v0.1 vs v0.2）

```
## 变更内容
- 分片策略：按字数切 → 按条款切（政策类）
- 检索：单路向量 → BM25+向量+RRF+rerank
- 闸门：阈值统一 0.6 → 按风险分档

## 指标对比
| 指标 | v0.1 | v0.2 | Δ |
| Recall@5 | 0.71 | 0.87 | +16pt |
| Faithfulness | 0.78 | 0.91 | +13pt |
| 漏放率 | 18% | 4.2% | -13.8pt |
| 人工介入率 | 12% | 31% | +19pt |

## 失败分析
badcase 42 条 → 检索缺失 18 / 分片错误 11 / 政策理解 8 / 工具误调 5
```

---

## 9. 技术选型与部署

| 模块 | 选型 | 理由 |
|---|---|---|
| 编排 | LangGraph `StateGraph` | 条件边 + interrupt 支持人工介入 |
| API | FastAPI + SSE | 流式输出，前端好接 |
| 向量库 | PostgreSQL + pgvector | 一个库同时存业务数据和向量，少一个组件 |
| 关键词检索 | 自建 BM25（rank_bm25）或 ES | 订单号/SKU 必须靠关键词 |
| Embedding | bge-m3 或 bge-large-zh-v1.5 | 中文电商语料表现稳 |
| Rerank | bge-reranker-v2-m3 | 开源可本地跑，成本低 |
| LLM | 豆包 / 通义 / DeepSeek API | 便宜、中文好；主答用大模型，分类改写用小模型 |
| 观测 | Langfuse（自托管 Docker） | 全链路 trace + 成本面板 |
| 审核台 | Streamlit | 半天能做完 |
| 部署 | Docker Compose | 一条命令起全套 |

```
services:
  api        # FastAPI
  web        # Streamlit 审核台
  postgres   # pgvector
  redis      # 会话缓存
  langfuse   # 观测
```

---

## 10. 六周日程（细化到天）

### 第 1 周：数据 + 检索

| 天 | 任务 | 产出 |
|---|---|---|
| D1 | 建仓、写任务边界表、定 12 个意图 | `docs/boundary.md`、`intents.py` |
| D2 | 造 mock 订单/商品/规则库 | `mock/seed.sql`（100 订单、30 SKU） |
| D3 | 整理店铺政策 20 篇 + 平台规则 100 页 | `data/raw/` |
| D4 | 清洗 + 分类 + 分片 + metadata | `data/chunks.jsonl` |
| D5 | 建双索引：pgvector + BM25 | `retrieval/index.py` |
| D6 | RRF 融合 + rerank | `retrieval/pipeline.py` |
| D7 | 50 条 query 初测 + 调参 | `eval/baseline_report.md` |

### 第 2 周：Workflow

| 天 | 任务 |
|---|---|
| D1 | 定义 `State`、搭图骨架、跑通空图 |
| D2 | normalize + guard + classify（含 few-shot + 结构化输出） |
| D3 | retrieve + rerank 接入 |
| D4 | compose（引用格式、语气、拒答模板） |
| D5 | SSE 流式 + Langfuse 接入 |
| D6 | 每节点单测 + state 快照回放 |
| D7 | 端到端跑 50 条，记录失败类型 |

### 第 3 周：工具与 Agent

| 天 | 任务 |
|---|---|
| D1–D2 | 6 个工具实现 + mock DB 查询 |
| D3 | Agent 子图（ReAct）+ 四道刹车 |
| D4 | multi_hop 判定规则 + 与主图衔接 |
| D5 | 30 条工具场景测试 |
| D6–D7 | 联调、修工具误调 |

### 第 4 周：闸门与审核台

| 天 | 任务 |
|---|---|
| D1 | 置信度五个分项实现 |
| D2 | 阈值标定（画 PR 曲线） |
| D3 | 硬规则 block 列表 |
| D4–D5 | Streamlit 审核台 + 操作落库 |
| D6 | 回流机制（版本化 + 影子索引） |
| D7 | 闸门效果验证（漏放率 / 介入率） |

### 第 5 周：评测

| 天 | 任务 |
|---|---|
| D1–D3 | 200 条 golden set 编写（最硬的一周） |
| D4 | 跑分脚本 + RAGAS + LLM judge |
| D5 | 指标看板 |
| D6 | v0.1 vs v0.2 对比 |
| D7 | 失败分析归类 |

### 第 6 周：压测、开源与收尾

不安排真实用户试用。原先靠试用拿到的"真实感"，改由三样东西支撑：**对抗样本**（越狱、诱导承诺、隐私套取）、**公开语料模拟的对话**（黑猫投诉/问大家句式拼成多轮）、**离线全量回归**（220 条跑终版指标）。这三样比真实用户更可控，也更容易在面试里给出可复现的数字。

| 天 | 任务 |
|---|---|
| D1 | 补对抗样本：越狱 10 条、诱导承诺 10 条、隐私套取 10 条，全部入评测集 |
| D2 | 离线全量回归（220 条），出终版指标报告 |
| D3 | 压测方案设计：脚本、三种负载场景（稳态/突发/长会话）、指标口径（P50/P95/P99、错误率、token 速率） |
| D4 | locust 压测 20 / 50 / 100 并发，定位瓶颈（检索、rerank、LLM 首 token、DB 连接池） |
| D5 | 优化瓶颈 + 复测，写压测报告（瓶颈归因 + 改进前后对比） |
| D6 | 开源打磨：README（架构图 + 指标表 + 三个失败复盘）、LICENSE、目录整理、数据脱敏、一键启动脚本 |
| D7 | 演示录屏（3 分钟，含闸门拦截、转人工、审核台回流三个场景）+ 技术文章 + 面试材料 |

> 如果之后还想要一点外部反馈，成本最低的版本是找 3–5 个朋友做 30 条盲测（不告诉他们对面是 AI），半天能做完，不占用上面任何一天。

---

## 11. 三个必须提前准备的失败复盘

面试官几乎必问"你踩过什么坑"，准备这三个，每个都要有数字：

1. **分片把政策切断**：早期按 500 字硬切，"质量问题 15 天可退、运费卖家承担"被切成两段，导致模型答成 7 天。改成"一条规则一个 chunk"后，政策类准确率从 62% → 89%。
2. **工具误调用**：用户问"能便宜点吗"，Agent 调了 `check_return_eligibility`。原因是工具描述写得太笼统。改法：工具 description 补正例/反例 + 加意图前置过滤，误调率从 23% → 6%。
3. **上下文污染**：多轮对话里用户先问 A 商品，再问 B 商品，指代消解没做好，答案串了。改法：状态里显式存 `active_sku`，normalize 节点强制刷新。

---

## 12. 面试话术（背下来）

**开场（30 秒版）**

> 我做过一个电商售后客服的 AI 应用。它不是纯 Agent，而是 Workflow 兜主干、Agent 处理长尾的混合架构。核心解决的是一个业务问题：售后场景里 AI 一旦乱承诺就会产生真实赔付，所以我做了一套置信度闸门和人工审核回流机制。最终自动解决率 58%，转人工率 32%，漏放率控制在 4% 以内。

**五个必答题**

1. **为什么不用纯 Agent？**
   > 售后是规则密集型业务，7 天还是 15 天、运费谁承担，这些有明确条款，让模型自由规划只会引入不确定性。我用 Workflow 固定主链路，保证可测试、可回放、可审计；只有需要同时查订单和政策的多跳问题才交给 Agent，而且限制 5 步。

2. **置信度阈值怎么定的？**
   > 不拍脑袋。用 200 条标注集跑出 confidence 和正确性的分布，画漏放率-人工介入率的权衡曲线，选了漏放率 4.2%、介入率 31% 的点。理由是售后一次错误回复的赔付成本远高于一次人工成本。

3. **检索怎么优化的？**
   > 三个动作：政策类改成按条款分片而不是按字数；检索前用意图做 doc_type 过滤；BM25 + 向量 RRF 融合后接 bge-reranker。Recall@5 从 0.71 到 0.87。

4. **怎么防止模型瞎编或乱承诺？**
   > 三层：compose 强制带引用，没引用不出政策结论；gate 里 citation_coverage 用 NLI 校验引用是否真支持该句，假引用不算覆盖；硬规则直接 block 金额承诺和时效承诺。加上 30 条无答案样本专门测拒答。

5. **下一步你会优化什么？**
   > 三个方向：一是把回流的新 FAQ 做影子索引 + 回归集门禁，避免引入新错误；二是按类目做检索路由（服装/食品/电器的售后逻辑差异大，现在共用一个索引）；三是把用户满意度信号接进评测，现在只有正确率没有体验指标。

---

## 13. 今天就能开始的三件事

1. 把第 1 节的任务边界表抄下来，改成你自己的店铺设定（改 3–5 条边界，让它有你的判断）。
2. 造 100 条 mock 订单（`mock/seed.sql`），把六种状态铺满。
3. 整理 20 篇店铺政策 + 100 页平台规则，跑通"清洗 → 分片 → 向量入库 → 检索"最小闭环，手写 20 条 query 看 Recall。

第 3 步跑完把 Recall 数字记下来，那是你 v0.1 的基线，后面所有优化都要跟它比。
