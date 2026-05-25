# ShopMind

 **基于多智能体协作的电商智能推荐引擎**

ShopMind 通过 **Supervisor 模式** 或 **LangGraph DAG 流水线** 编排四个专业化的 AI 智能体 —— **用户画像**、**商品推荐**、**库存决策** 和 **营销文案生成**。项目将 LLM 推理、向量搜索、A/B 实验和实时监控整合为一个生产级的 FastAPI 服务。

---

## ✨ 核心特性

| 特性 | 描述 |
|------|------|
| **多智能体协作** | 四个领域专用智能体并行与串行协同运行，每个智能体拥有独立的重试、超时和优雅降级机制。 |
| **双编排模式** | **Supervisor** — 并发派发 + 聚合，适用于生产环境；**LangGraph DAG** — 显式有向无环图，便于流水线可视化与扩展。 |
| **LLM 驱动的智能** | 基于 RFM + LLM 的用户分群、LLM 商品重排序、营销文案自动生成 —— 全部基于 OpenAI 兼容 API（通义千问、DeepSeek 等）。 |
| **向量语义搜索** | 基于 Milvus 向量嵌入的商品召回，实现超越关键词匹配的深度语义检索。 |
| **内置 A/B 测试** | 基于 Thompson Sampling 的自适应流量分配，支持确定性分桶和分组指标统计。 |
| **实时监控** | 智能体级别的延迟/成功率追踪、业务事件指标（CTR / CVR / GMV）以及实验统计数据。 |
| **优雅降级** | 每个智能体和基础设施服务（Redis、Milvus、MySQL）在故障时安全降级 —— 推荐流程永不中断。 |
| **合规文案生成** | 营销文案在交付前经过违禁词过滤和广告法合规检查。 |

---

## 🌟 为什么选择 ShopMind？

传统电商推荐系统通常面临以下痛点：

- **单点推荐算法**：协同过滤或内容推荐各自为战，缺乏多维度融合
- **冷启动问题**：新用户、新商品缺乏有效推荐
- **LLM 接入门槛高**：大模型能力难以快速落地到推荐场景
- **A/B 测试成本高**：需要额外搭建实验平台

ShopMind 的解决方案：

1. **多智能体架构**：用户画像、商品召回、库存决策、文案生成各司其职，通过编排层灵活组合
2. **双模式编排**：生产环境用 Supervisor 高并发处理，研发调试用 LangGraph 可视化流水线
3. **LLM 原生集成**：用户分群、商品重排、文案生成均支持 LLM 驱动，同时保留规则兜底
4. **开箱即用的 A/B 测试**：内置 Thompson Sampling 引擎，无需外部实验平台

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                          FastAPI 应用服务                            │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                    请求入口 (main.py)                          │  │
│  │  POST /api/v1/recommend       POST /api/v1/recommend/graph   │  │
│  │  GET  /api/v1/experiments     GET  /api/v1/metrics            │  │
│  │  GET  /health                                                  │  │
│  └──────────────┬────────────────────────────────────────────────┘  │
│                 │                                                   │
│         ┌───────┴────────┐                                          │
│         │  Supervisor    │  ←── A/B 测试引擎（路由 & Thompson）     │
│         │  编排器         │                                          │
│         └───────┬────────┘                                          │
│                 │                                                   │
│    ┌────────────┼────────────┐────────────┐                        │
│    ▼            ▼            ▼            ▼                         │
│ ┌────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐                  │
│ │ 用户   │ │ 商品     │ │ 库存     │ │ 营销     │                  │
│ │ 画像   │ │ 推荐     │ │ 决策     │ │ 文案     │                  │
│ │ 智能体 │ │ 智能体   │ │ 智能体   │ │ 智能体   │                  │
│ └───┬────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘                  │
│     │           │            │            │                         │
│     └───────────┴────────────┴────────────┘                         │
│                 ▼                                                    │
│          ┌──────────────┐                                           │
│          │  聚合器       │  （结果融合、库存过滤、                    │
│          └──────────────┘   文案关联）                              │
└─────────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐   ┌──────────────────┐   ┌──────────────────┐
│     Redis     │   │      Milvus      │   │      MySQL       │
│   特征存储     │   │    向量数据库     │   │    业务数据       │
│ 用户行为缓存   │   │  商品向量嵌入     │   │ 商品/用户/库存    │
│ 实时特征       │   │  语义相似度搜索   │   │ 持久化存储        │
└───────────────┘   └──────────────────┘   └──────────────────┘
```

---

## 🔄 数据流程

### Supervisor 编排模式（`POST /api/v1/recommend`）

**三阶段流水线**，每个阶段内支持并行执行：

```
┌─────────────────────────────────────────────────────────────────┐
│ 阶段 1 [并行执行]                                                │
│   ├─ 用户画像智能体  → LLM 驱动的用户分群（RFM + 标签）          │
│   └─ 商品推荐智能体  → 向量召回（Milvus）或模拟商品池             │
├─────────────────────────────────────────────────────────────────┤
│ 阶段 2 [并行执行]                                                │
│   ├─ 商品推荐智能体（重排序）→ LLM 重排序 / 规则兜底             │
│   └─ 库存决策智能体        → 实时库存检查与限购                   │
├─────────────────────────────────────────────────────────────────┤
│ 阶段 3 [串行执行]                                                │
│   └─ 营销文案智能体  → 基于用户分群的文案生成 + 合规检查          │
└─────────────────────────────────────────────────────────────────┘
```

### LangGraph DAG 流水线（`POST /api/v1/recommend/graph`）

```
[初始化] → [并行阶段1] → [并行阶段2] → [过滤] → [营销文案] → [聚合] → [结束]
             ├─ 用户画像     ├─ 重排序
             └─ 商品召回     └─ 库存检查
```

两种模式共享相同的智能体组件。LangGraph 模式将执行拓扑显式表达为有向无环图，便于调试、可视化和扩展。

---

## 🤖 智能体详解

### 用户画像智能体（UserProfileAgent）

通过结合 Redis 行为特征与 LLM 推理，执行**实时用户画像**：

- 通过 Redis 特征存储收集浏览/点击/收藏/购买行为
- 将用户分为基于 RFM 模型的群体：`new_user`（新用户）、`active`（活跃用户）、`high_value`（高价值用户）、`price_sensitive`（价格敏感用户）、`churn_risk`（流失风险用户）
- 提取偏好信息（品类、价格区间）和实时标签（活跃时段、风格偏好）
- Redis 不可用时回退到上下文提供的默认值

### 商品推荐智能体（ProductRecAgent）

实现**两阶段召回 + 重排序**流水线：

- **召回阶段**：Milvus 向量相似度搜索（首选）→ 模拟商品池 + 品类优先排序（兜底）
- **重排序阶段**：基于 LLM 的智能重排序（首选）→ 基于规则的评分：品类匹配（+100）、价格适配（+10）、新品加权（+5）（兜底）
- 应用多样性控制：品类交叉、卖家去重、新品提权

### 库存决策智能体（InventoryAgent）

处理**实时库存决策**：

- 查询 MySQL 获取实时库存水平（不可用时回退到商品静态库存值）
- 生成分级告警：`critical`（≤50 件，紧急补货）/ `warning`（≤100 件，计划补货）
- 动态计算限购数量：库存紧张时限购 1 件，热销商品低库存限购 2 件，热销商品一般限购 3 件

### 营销文案智能体（MarketingCopyAgent）

为不同用户分群生成**合规营销文案**：

| 用户分群 | 文案风格 |
|----------|---------|
| `new_user`（新用户） | 温暖欢迎、新客专属优惠、降低决策门槛 |
| `high_value`（高价值用户） | 尊享感、VIP 专属、品牌价值强调 |
| `price_sensitive`（价格敏感） | 性价比、促销价、限时特惠、节省金额 |
| `active`（活跃用户） | 商品亮点、使用场景、情感共鸣 |
| `churn_risk`（流失风险） | 情感召回、专属折扣、紧迫感 |

- 所有生成文案均经过违禁词过滤（广告法合规检查）

### 基础智能体（BaseAgent）

所有智能体继承自 `BaseAgent`，提供：

- **模板方法模式**：`run()` → `_execute()`，内置计时、重试和降级
- **自动重试**：`tenacity` 指数退避（每个智能体可独立配置）
- **优雅降级**：返回 `AgentResult(success=False, confidence=0.0)` 而非抛出异常
- **错误率追踪**：`error_rate` 属性用于监控

---

## 🧪 A/B 实验引擎

| 能力 | 详情 |
|------|------|
| **流量分桶** | 确定性分桶：`MD5(user_id + experiment_id) % bucket_count` |
| **自适应分配** | Thompson Sampling + Beta 分布，自动调整流量比例 |
| **实验层级** | 支持智能体级别和模型参数级别的实验 |
| **默认实验** | 推荐策略（`rule_based` vs. `llm`）、文案风格（`formal` vs. `casual`） |

---

## 📊 监控体系

| 维度 | 指标 | 采集点 |
|------|------|--------|
| 智能体性能 | 调用次数、成功率、平均延迟 | 每次请求后调用 `MetricsCollector.record_agent_call()` |
| 业务事件 | CTR / CVR / GMV | `record_business_event()` |
| A/B 实验 | 分组均值与标准差 | `ABTestEngine.get_stats()` |

所有指标通过 `GET /api/v1/metrics` 暴露，实验详情通过 `GET /api/v1/experiments` 查看。

---

## 🛠️ 技术栈

| 层级 | 技术 |
|------|------|
| **Web 框架** | FastAPI + Uvicorn |
| **AI / LLM** | LangChain Core, LangChain OpenAI, LangGraph |
| **向量数据库** | Milvus（通过 PyMilvus） |
| **缓存** | Redis（有序集合存储行为序列） |
| **数据库** | MySQL（SQLAlchemy 异步） |
| **容错** | Tenacity（指数退避重试） |
| **可观测性** | structlog（结构化日志） |
| **配置管理** | Pydantic Settings（支持 .env 文件） |
| **容器化** | Docker + Docker Compose |

---

## 🚀 快速开始

### 环境要求

- Python 3.12+
- Docker & Docker Compose（用于 Redis、Milvus、MySQL）

### 1. 克隆仓库

```bash
git clone https://github.com/your-username/Shop-Mind.git
cd Shop-Mind
```

### 2. 创建虚拟环境

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的配置：

```ini
# LLM 配置（OpenAI 兼容 API）
ECOM_LLM_API_KEY=sk-your-api-key
ECOM_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
ECOM_LLM_MODEL=qwen-plus

# Redis
ECOM_REDIS_URL=redis://localhost:6379/0

# Milvus
ECOM_MILVUS_HOST=localhost
ECOM_MILVUS_PORT=19530

# 数据库（开发环境使用 SQLite，生产环境使用 MySQL）
ECOM_DATABASE_URL=sqlite:///./ecommerce.db
ECOM_MYSQL_DATABASE_URL=

# A/B 测试
ECOM_AB_TEST_ENABLED=true
```

### 4. 安装依赖

```bash
pip install -r requirements.txt
```

### 5. 启动基础设施服务

```bash
docker compose up -d redis mysql milvus
```

### 6. 启动 API 服务

```bash
python main.py
```

服务启动后访问 `http://localhost:8000`，交互式 API 文档可在 `http://localhost:8000/docs` 查看。

### 7. 快速验证

```bash
# 健康检查
curl http://localhost:8000/health

# 获取推荐
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_001", "scene": "homepage", "num_items": 5}'
```

---

## 📡 API 接口文档

### 健康检查

```bash
curl http://localhost:8000/health
```

**响应示例：**
```json
{ "status": "healthy", "model": "qwen-plus" }
```

### 个性化推荐（Supervisor 模式）

```bash
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_001",
    "scene": "homepage",
    "num_items": 5,
    "context": {
      "preferred_categories": ["phones", "tablets"],
      "device": "mobile"
    }
  }'
```

**响应示例：**
```json
{
  "request_id": "req_abc123",
  "user_id": "user_001",
  "products": [...],
  "marketing_copies": [...],
  "agent_results": {...},
  "total_latency_ms": 1234.5
}
```

### LangGraph 流水线推荐

```bash
curl -X POST http://localhost:8000/api/v1/recommend/graph \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_001",
    "scene": "homepage",
    "num_items": 3
  }'
```

### 查看 A/B 实验状态

```bash
curl http://localhost:8000/api/v1/experiments
```

### 查看系统监控指标

```bash
curl http://localhost:8000/api/v1/metrics
```

### 记录 A/B 实验结果

```bash
curl -X POST "http://localhost:8000/api/v1/experiments/{experiment_id}/outcome?group=treatment&success=true"
```

---

## 📁 项目结构

```
Shop-Mind/
├── main.py                        # FastAPI 入口 — 路由、生命周期、CORS、OpenAPI 定制
├── config/
│   └── settings.py                # Pydantic Settings — 环境变量、LLM 配置、超时、基础设施端点
│
├── models/
│   ├── schemas.py                 # Pydantic 模型 — UserProfile、Product、AgentResult、API 请求/响应
│   └── database.py                # SQLAlchemy ORM — products、user_profiles、user_behaviors、inventory_log
│
├── agents/                        # 智能体层（全部继承 BaseAgent）
│   ├── base_agent.py              # 抽象基类 — 重试、超时、降级、错误率追踪
│   ├── user_profile_agent.py      # 用户画像智能体 — LLM 分群 + RFM + 实时标签
│   ├── product_rec_agent.py       # 商品推荐智能体 — 向量召回 + LLM 重排 + 规则兜底
│   ├── inventory_agent.py         # 库存决策智能体 — 库存检查、告警、动态限购
│   └── marketing_copy_agent.py    # 营销文案智能体 — 5 种分群模板 + LLM 生成 + 合规检查
│
├── orchestrator/                  # 编排层
│   ├── supervisor.py              # Supervisor 编排器 — 并行派发 + 聚合
│   └── graph.py                   # LangGraph 状态图 — DAG 流水线
│
├── services/                      # 基础设施服务
│   ├── feature_store.py           # Redis 特征存储 — 行为序列 + 滑动窗口 RFM
│   ├── vector_store.py            # Milvus 向量存储 — 商品嵌入检索
│   ├── mysql_database.py          # MySQL 异步数据库 — SQLAlchemy async_engine
│   ├── ab_test.py                 # A/B 测试引擎 — 分桶、Thompson Sampling、统计
│   └── metrics.py                 # 指标收集器 — 智能体延迟、成功率、业务事件
│
├── tests/
│   └── test_ab_test.py            # A/B 测试引擎单元测试
│
├── docker-compose.yml             # Redis + Milvus + MySQL 容器编排
├── Dockerfile                     # Python 应用容器镜像
├── requirements.txt               # Python 依赖
├── .env.example                   # 环境变量模板
└── LICENSE                        # MIT 许可证
```

---

## 🔧 配置参考

所有配置通过 `ECOM_` 前缀的环境变量（或 `.env` 文件）管理：

| 变量名 | 默认值 | 描述 |
|--------|--------|------|
| `ECOM_LLM_API_KEY` | `""` | OpenAI 兼容 LLM 服务的 API 密钥 |
| `ECOM_LLM_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | LLM API 基础 URL |
| `ECOM_LLM_MODEL` | `qwen-plus` | LLM 推理模型名称 |
| `ECOM_LLM_TEMPERATURE` | `0.7` | LLM 生成温度 |
| `ECOM_LLM_MAX_TOKENS` | `2048` | LLM 单次响应最大 Token 数 |
| `ECOM_REDIS_URL` | `redis://localhost:6379/0` | Redis 连接 URL |
| `ECOM_FEATURE_TTL_SECONDS` | `86400` | 特征存储过期时间（24 小时） |
| `ECOM_MILVUS_HOST` | `localhost` | Milvus 主机地址 |
| `ECOM_MILVUS_PORT` | `19530` | Milvus 端口 |
| `ECOM_MILVUS_COLLECTION` | `product_embeddings` | Milvus 集合名称 |
| `ECOM_MILVUS_DIMENSION` | `768` | 向量嵌入维度 |
| `ECOM_DATABASE_URL` | `sqlite:///./ecommerce.db` | 开发环境数据库 URL |
| `ECOM_MYSQL_DATABASE_URL` | `""` | 生产环境 MySQL URL（为空则禁用） |
| `ECOM_AB_TEST_ENABLED` | `true` | 启用/禁用 A/B 测试 |
| `ECOM_AGENT_TIMEOUT_USER_PROFILE` | `5.0` | 用户画像智能体超时时间（秒） |
| `ECOM_AGENT_TIMEOUT_PRODUCT_REC` | `8.0` | 商品推荐智能体超时时间（秒） |
| `ECOM_AGENT_TIMEOUT_MARKETING_COPY` | `10.0` | 营销文案智能体超时时间（秒） |
| `ECOM_AGENT_TIMEOUT_INVENTORY` | `5.0` | 库存决策智能体超时时间（秒） |

---

## ❓ 常见问题

### Q: 没有 LLM API Key 可以使用吗？

可以。ShopMind 内置了规则兜底机制，当 LLM 不可用时会自动回退到基于规则的推荐策略和文案模板。你可以在不配置 `ECOM_LLM_API_KEY` 的情况下运行项目进行开发和测试。

### Q: 不使用 Milvus 可以吗？

可以。当 Milvus 不可用时，商品推荐智能体会自动回退到模拟商品池进行推荐。生产环境建议使用 Milvus 以获得更好的语义搜索效果。

### Q: 支持哪些 LLM 模型？

ShopMind 基于 OpenAI 兼容 API，支持所有提供 OpenAI 格式接口的模型，包括：
- 通义千问（Qwen）系列
- DeepSeek 系列
- OpenAI GPT 系列
- 其他兼容 OpenAI API 格式的大模型

### Q: 如何在生产环境部署？

推荐使用 Docker Compose 部署：

```bash
# 1. 配置生产环境变量
cp .env.example .env
# 编辑 .env，设置 ECOM_MYSQL_DATABASE_URL 使用 MySQL

# 2. 启动所有服务
docker compose up -d

# 3. 构建并启动应用
docker compose up -d app
```

### Q: 如何添加新的智能体？

1. 在 `agents/` 目录下创建新的智能体类，继承 `BaseAgent`
2. 实现 `_execute()` 方法
3. 在 `orchestrator/supervisor.py` 和 `orchestrator/graph.py` 中注册新智能体
4. 在 `models/schemas.py` 中定义相应的数据模型

---

## 🗺️ 路线图

- [ ] 📱 前端展示面板 — 推荐结果可视化与 A/B 实验看板
- [ ] 🔌 更多向量数据库支持 — Qdrant、Weaviate
- [ ] 📝 实时日志流 — WebSocket 推送智能体执行日志
- [ ] 🔄 增量学习 — 基于用户反馈的在线学习与模型更新
- [ ] 🌐 多语言支持 — 国际化文案生成
- [ ] 📊 更多实验策略 — MAB、UCB 等多臂老虎机算法
- [ ] 🐍 CLI 工具 — 命令行快速测试与调试
- [ ] 📦 K8s 部署支持 — Helm Chart 与 Kubernetes 编排

---

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

1. **Fork** 本仓库
2. **创建** 功能分支：`git checkout -b feature/your-feature`
3. **提交** 更改：`git commit -m "feat: add your feature"`
4. **推送** 分支：`git push origin feature/your-feature`
5. **创建** Pull Request

### 开发规范

- 代码风格遵循 Ruff 格式化规范
- 新增功能请补充单元测试
- Commit message 遵循 [Conventional Commits](https://www.conventionalcommits.org/) 规范
- 提交前请确保所有测试通过：`pytest tests/`
