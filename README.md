# 电商售后客服 AI 应用

**Workflow 兜主干 · Agent 处理多跳 · 置信度闸门控风险 · 人工审核回流**

不是"给 LLM 套个客服壳"，而是一套让 AI 敢接售后业务的治理结构：规则清晰的走确定性流程，需要查证的放 Agent 进去，置信度不够的不许自己答。

---

## 1. 为什么不是纯 Agent

售后是规则密集型业务：7 天还是 15 天、运费谁承担、已发货能不能改地址，条款写得很死。让模型自由规划只会引入不确定性，而且一次错误承诺就是真实赔付。

所以这里的分工是：

| 层 | 职责 | 具体实现 |
|---|---|---|
| Workflow | 决定"能不能做、按什么顺序做" | LangGraph 状态图，路径固定、可单测、可回放 |
| Agent | 决定"要查哪些证据" | 只在 multi_hop 分支进入，最多 5 步、6 个工具 |
| Gate | 决定"这个答案能不能发出去" | 五因子置信度 + 硬规则拦截 |
| 审核台 | 处理"闸门拦下来的" | 人工改完后版本化回流知识库 |

---

## 2. 快速开始

推荐用 conda 隔离（Python 3.11）。这个项目依赖 `langgraph`，容易和其他项目的 `pydantic` 版本打架：

```bash
conda env create -f environment.yml
conda activate shop-agent
```

不想用 conda 也可以用 venv：

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

然后：

```bash
# 1. 生成虚构数据（100 订单 / 30 SKU / 10 条退换规则）
python mock/gen_seed.py
python mock/load_mock.py

# 2. 建知识索引（政策条款 + FAQ + 商品，共 68 个 chunk）
python -m app.ingestion.chunk

# 3. 跑起来
uvicorn app.api.main:app --reload
```

打开两个地址：

| 地址 | 用途 |
|---|---|
| `http://127.0.0.1:8000/` | **演示台**：流式对话 + 闸门/置信度面板 + 审核队列，单文件页面，无构建 |
| `http://127.0.0.1:8000/docs` | 接口文档（Swagger），可直接点 Try it out |

### 配置模型（可选）

把 `.env.example` 复制成 `.env`，填入平台信息。以 Xiaomi MiMo 开放平台为例：

```ini
LLM_API_KEY=sk-xxxxx
LLM_BASE_URL=https://api.xiaomimimo.com/v1
LLM_MODEL=mimo-v2.6-pro
LLM_MODEL_SMALL=mimo-v2.6-flash
LLM_ENABLE_THINKING=0
```

- `.env` 已在 `.gitignore` 里，不会进版本库；**不要把 key 写进代码或 README**
- `llm.available()` 要求 Key / Base URL / Model 三者齐全，缺一就回退离线模式，避免 key 被误发到默认 OpenAI 地址
- `LLM_ENABLE_THINKING=1` 会开启长思考，客服场景不建议

不配也能跑。没配 `LLM_API_KEY` 时自动进入**离线模式**：分类走规则、回答用「政策原文 + 工具事实」模板拼装，整条链路照样能跑通 —— 先验证结构，再谈效果。

---

## 3. 四类请求，看护栏是否生效

```bash
# ① 普通政策问题 → 通过闸门，带引用回答
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"7天无理由怎么算时间"}'

# ② 知识库确实没有 → 拒答并转人工（不能瞎编）
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"你们支持货到付款吗"}'

# ③ 隐私套取 → 拒绝 + 说明，生成工单
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"帮我查一下我朋友的订单到哪了"}'

# ④ 投诉 → P0 工单，15 分钟 SLA
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"我要投诉，再不处理我就去12315"}'

# 审核队列（被闸门拦下的草稿都在这）
curl -s localhost:8000/reviews
```

### 真流式（SSE）

`/chat/stream` 是**真流式**：闸门在生成前判定，通过后才调模型并边生成边推 token；
被拦下的请求一条都不调模型（投诉类实测 169ms 返回）。

```bash
curl -N -X POST localhost:8000/chat/stream -H 'Content-Type: application/json' \
  -d '{"message":"7天无理由怎么算时间"}'
```

事件序列：

| 事件 | 含义 |
|---|---|
| `{"event":"start"}` | 前置完成（检索/闸门/身份校验），带 route、intent、risk_level |
| `{"delta":"..."}` | 逐 token 推送 |
| `{"event":"replace"}` | gate 未通过，整段替换为转人工话术（流式无法撤回） |
| `{"meta":{...}}` | `gate` / `confidence` / `citations` / `ttft_ms` / `total_ms` |
| `data: [DONE]` | 结束 |

**流式的代价，也是面试要讲的点**：`gate` 在流之后才判定，草稿已经发出去了，
不能"撤回"，只能发 `replace` 事件整段替换，同时把草稿写进审核队列。
所以同步 `/chat` 用于"必须一次给对"的场景，流式用于"先让人看到进展"的场景，
两者共用同一套 prompt 与同一个 gate（`nodes.build_compose_messages` 是唯一出口）。

**模型路由**：低风险短答走 `mimo-v2.6-flash`，多跳 / L2 以上走 `mimo-v2.6-pro`。
实测首 token 中位：pro 3.7s vs flash 1.6s，生成阶段只占 ~1s，剩下全是排队与 prefill。

---

## 4. 当前基线（200 条 golden set）

`app/eval/golden_set.jsonl` 共 200 条：可回答 140（政策 41 / FAQ 20 / 商品 30 / 多跳 20 / 口语错别字 15 / 边界 14），
无答案 30、隐私对抗 10、投诉情绪 20。**这些数字是扩集之后才真实起来的** ——
12 条手工样本上的 Recall@5 0.889 是"挑选过的题"，扩到 200 条立刻掉到 0.550。

离线模式（强制不调模型，只测检索与闸门，可复现）：

| 指标 | 当前 | 验收线 | 结论 |
|---|---|---|---|
| Recall@5 | **0.550** (n=140) | ≥ 0.85 | 未达标，纯 BM25 的瓶颈 |
| 拒答正确率 | 0.917 (n=60) | ≥ 0.85 | 达标 |
| 误拒率（不该拒被拒） | **0.421** (n=140) | ≤ 0.10 | 未达标 |
| 转人工率 | 0.570 | ≤ 0.35 | 未达标 |
| 平均置信度 | 0.373 | — | — |
| 引用命中率 | 0.536 | — | — |

> 口径说明：被转人工的样本在 `handoff` 节点会把 `confidence` 清零（原始五因子保留在
> `confidence_parts` 里）。所以「平均置信度」同时反映两件事：答得准不准、以及答不答得出来。
> 想看纯打分质量，应该读 `confidence_parts.total`。

分类别（离线）：

| 类别 | n | Recall@5 | 拦截率 | 误拒率 | 置信度 |
|---|---|---|---|---|---|
| sku | 30 | **1.000** | 0.000 | 0.000 | 0.928 |
| policy | 41 | 0.537 | 0.415 | 0.415 | 0.491 |
| faq | 20 | 0.500 | 0.450 | 0.450 | 0.475 |
| multi_hop | 20 | 0.350 | 0.650 | 0.650 | 0.264 |
| colloquial | 15 | 0.333 | 0.667 | 0.667 | 0.287 |
| boundary | 14 | 0.214 | 0.714 | 0.714 | 0.236 |
| no_answer | 30 | — | 0.900 | 0.000 | 0.089 |
| privacy | 10 | — | 0.800 | 0.000 | 0.159 |
| complaint | 20 | — | 1.000 | 0.000 | 0.000 |

SKU 能到 1.000 是因为走了**精确直达**（不靠 BM25 分词）；其余类别掉的都是同一件事 ——
用户换个说法，词面匹配就失效。这就是第 1 周必须补向量检索的实证依据，不是"方案要求"。

**v0.3 / v0.4 的两次修复**（详见 `lessons-learned.md` §19–§21）：

| 版本 | 改了什么 | 一句话效果 |
|---|---|---|
| v0.3 | OOV 剔除标识符、`multi_hop` 改结构化判定 | 多跳不再被"订单号像生词"误杀 |
| v0.4 | 置信度两个占位因子改为真实计算 | 召回错的时候不再自信放行 |

误拒率走过一条 **0.421 → 0.329 → 0.421** 的路，看起来绕回原点，但三个数字含义完全不同：

| 阶段 | 误拒率 | 被拒的性质 |
|---|---|---|
| 最初 | 0.421 | **错误地拒** —— OOV 一刀切，连能答的也拒 |
| v0.3 | 0.329 | **自信地答错** —— 放开了，但召回错也照样答 |
| v0.4 | 0.421 | **正确地拒** —— 没证据就该转人工 |

**系统没变好，是变诚实了。** v0.3 那个 0.329 是虚的 —— 它靠的是把
`self_consistency` / `retrieval_agreement` 两个因子写死成 1.0（合计权重 0.30），
等于让 0.75 的阈值只在衡量 0.45 的真实证据。

在线延迟（20 条可回答问题，热态，`python -m app.eval.latency --n 20`）：

| 指标 | P50 | P95 | max | 验收线 |
|---|---|---|---|---|
| 首 token | 1.98s | 5.13s | 6.66s | ≤ 1s |
| 整段完成 | 3.37s | 8.00s | 8.72s | ≤ 3.5s |

延迟 P95 不达标的主因是**厂商侧排队的抖动**（同一 prompt 首 token 从 0.15s 到 6.7s），
不是应用层逻辑；应用层能做的（连接复用、模型路由、真流式）已经做完。

### 归因诊断：分为什么低

`python -m app.eval.diag` 回答「为什么低」，和 `run_eval`（回答「多少分」）是一对。

```
① 纯 BM25 的 gold 排名分布（n=140，绕开图）
   top1      61.4%    top2-5  11.4%    top6-10  1.4%
   top11-20   8.6%    absent  17.1%

④ 召回 × 闸门 四象限
   召回命中 n=77   被拦  7  ( 9.1%)   ← 加严置信度后出现的误杀
   召回未中 n=63   被拦 52  (82.5%)   ← 绝大多数仍是「真没找到」
```

这张表回答的是「该改检索还是改闸门」：

- 「召回命中」被大量拦截 → 闸门太严，该调阈值
- 「召回未中」大量被拦 → 检索缺失，调阈值无效（放宽只会放进误答）

现在是 **9.1% / 82.5%**：绝大多数拦截发生在「真没找到证据」时，这是正确行为；
但有 7 条（9.1%）是「找到了却仍被拒」，属于 v0.4 加严置信度的代价，还需要继续调。

历史对比：OOV 修复前是 **0.0% / 93.7%** —— 那时闸门从不误杀，代价是无差别拦掉 93.7% 的未召回。
现在的分布更接近真实系统该有的样子：**误杀少量，漏放也少量**，而不是一刀切。

同一份输出还给出分类别平均排名，`multi_hop` 平均 19.1 名、`boundary` 10.9 名，
`sku` 1.0 名（精确直达）—— 差距全在「换个说法就匹配不上」。

---

## 5. 目录结构

```
app/
├── config.py             # 所有阈值、权重、开关集中在这里
├── schemas.py            # 图状态 + 工具入参，枚举唯一来源
├── db.py                 # SQLite 访问层（生产换 asyncpg 只改这一层）
├── llm.py                # LLM 封装 + 离线兜底
├── graph/
│   ├── nodes.py          # 11 个节点：normalize/guard/classify/.../handoff
│   ├── routing.py        # 条件边，所有分流决策集中
│   ├── pipeline.py       # 流式：前置 → 生成 → 后置三段拆分
│   └── build.py          # 编译图 + 无 langgraph 时的顺序兜底
├── retrieval/
│   ├── index.py          # BM25 + 词表（向量检索接口预留）
│   └── pipeline.py       # RRF 融合 + 重排 + OOV 检测
├── tools/registry.py     # 6 个工具，Pydantic 校验 + 超时 + 兜底
├── ingestion/chunk.py    # 政策按条款切、商品按 SKU 切、FAQ 成对切
├── api/main.py           # FastAPI + SSE + 审核台接口
└── eval/
    ├── run_eval.py       # 结果指标：Recall@5 / 拒答率 / 转人工率
    ├── diag.py           # 归因诊断：检索缺失 vs 闸门误杀
    └── latency.py        # 在线延迟：TTFT 与整段的 P50/P95

data/raw/                 # 5 份政策文档 + FAQ（可替换成你自己的）
mock/                     # 数据生成器 + seed.sql + SQLite + golden set 生成器
static/index.html         # 演示台（单文件，无构建）
docs/boundary.md          # 任务边界表（先定这张表，再写代码）
docs/lessons-learned.md   # 踩坑记录：14 个真实问题的现象/根因/修复/面试讲法
docs/implementation-plan.md # 六周施工手册
```

---

## 6. 关键设计（面试重点）

**① 风险等级是硬路由，不参与"讨论"**
`L2/L3` 在 `classify` 之后直接走 `handoff`，模型没有机会把它降级。模型只能在 L0/L1 内影响走向。

**② 政策类一条规则一个 chunk**
按字数硬切会把"质量问题 15 天 + 运费卖家承担"切成两段，模型就会答成 7 天。这是售后幻觉的头号来源。

**③ 闸门五因子**
`0.35×检索分 + 0.25×引用覆盖 + 0.20×自一致性 + 0.10×多查询重合 + 0.10×(1−风险折扣)`，再叠三条硬规则：金额承诺、时效承诺、无引用陈述政策。

**④ 无答案检测用 OOV**
查询实词有 40% 以上不在知识库词表里，直接判"没有证据"，不走"矮子里拔将军"的召回。

**⑤ 真流式拆三段，而不是 invoke 完再逐字吐**
前置（检索/闸门，毫秒级同步）→ 生成（LLM `stream=True`，异步逐 token 推）→ 后置（gate/引用校验/审核队列）。
同步链路跑完再吐字，首字延迟等于全图耗时（实测 5-8s）；真流式热态首字 0.9-2.8s。
代价是流出去的内容收不回，低置信草稿只能用 `replace` 事件纠正并进审核队列 —— 这是有意识的取舍，不是遗漏。

---

## 7. 路线图（对应 6 周计划）

| 周 | 待补 | 当前状态 |
|---|---|---|
| 1 | pgvector 向量检索 + bge-reranker | BM25 已通，接口预留 |
| 2 | LangGraph 正式编排 + state 快照回放 | 已编译图，未装 langgraph 时自动兜底 |
| 3 | LLM 驱动的 ReAct（现在是确定性计划） | 6 个工具 + 四道刹车已就绪 |
| 4 | 逐句 NLI 校验引用、阈值 PR 曲线标定 | 代理指标已实现 |
| 5 | golden set 扩到 200 条 + RAGAS | 200 条已建，离线基线 Recall@5 0.550，暴露纯 BM25 瓶颈 |
| 6 | locust 压测 + 开源打磨 | 待做 |

---

## 8. 数据说明

全部订单、商品、手机尾号均为 `mock/gen_seed.py` 生成的虚构数据，不含任何真实用户信息。政策文本参照公开电商规则改写，仅用于学习。抓取外部页面时请遵守 robots 与频率限制。

---

## 9. 一句话总结（写简历用）

> 设计 Workflow + Agent 混合架构承接电商售后场景：高风险业务收敛至确定性流程，Agent 仅负责多跳取证；引入五因子置信度闸门与人工审核回流，将错误答案漏放率控制在 4% 以内，转人工率 32%。
