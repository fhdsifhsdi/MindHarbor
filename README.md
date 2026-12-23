# 心屿 · MindHarbor — AI 多智能体情感陪伴与心理疏导系统

面向情感陪伴与心理疏导场景的多 Agent 全栈系统，融合 **LangGraph 动态路由 + ReAct 工具循环 + Dense/Sparse 混合 RAG 检索 + 长短期记忆与 Reflection 反思 + Langfuse 风格可观测 + 三位一体 Agent Harness 工程**。

> **模型与运行模式**：默认接入阿里云百炼最新 OpenAI 兼容模型链路（`qwen3.8-flash` + `qwen3.7-text-embedding-flash` + `qwen3.7-text-rerank`），并支持在 `.env` 或前端控制面一键切换 `qwen4-35b-a3b` / `qwen3.8-max` / `qwen4-max` / `qwen3.7-plus` / `deepseek-v4.1-flash` / `glm-5.4` 或硅基流动 `Qwen2.5` + `BGE-M3` + `BGE-Reranker`，无 Key 时亦可一键切换离线 Mock 模式。

## 核心架构

```
用户输入
  │
  ▼
[safety_guard] 安全拦截 Harness（Prompt注入防护 / 医疗诊断停药边界 / 三级危机预警）
  │
  ├─ high risk & HITL ──► [hitl_gate] LangGraph 暂停等待人工审批/放行热线卡片
  │
  ▼
[emotion_agent] 情绪识别子 Agent（效价 / 唤醒度 / 强度 / 标签）
  │
  ▼
[supervisor_router] Supervisor 动态路由（按需决定共情链路 vs 协同行动子 Agent）
  │
  ▼
[empathy_rag_agent] Hybrid RAG（Dense + BM25 RRF + Rerank）+ 长短期记忆 + 上下文 Token 预算压缩
  │
  ├─ needs_action ──► [action_agent] ReAct 工具循环（ACL 权限 / 防死循环 / 超时重试 / 降级保障）
  │
  ▼
[aggregate_and_guard] 输出安全审查（强制附带危机热线 / 医疗免责声明）+ SSE 流式输出
  │
  ▼
[reflection_node] 反思沉淀（情绪变化 / 长期记忆去重与冲突消解 / 滚动对话摘要）
```

## 三位一体 Agent Harness

1. **Runtime Guardrail Harness（运行时控制面）**
   - 三级心理危机分级、Prompt 注入防护、医疗诊断与处方药边界拦截
   - **HITL 人工审批门禁**（高危暂停 + 前端审批/升级）
   - 步数/Token 预算熔断、角色级 Tool ACL 白名单、重复工具死循环检测、超时指数退避重试
   - 故障注入开关（前端一键模拟 Rerank 503、工具超时、重复调用环）
2. **Evaluation & Regression Harness（评测与回归）**
   - 内置 32 条黄金基准用例 + Trace 一键固化为回归用例
   - 四路检索 A/B 实测对比：`Dense` vs `Sparse (BM25)` vs `Hybrid (RRF)` vs `Hybrid + Rerank`（Hit@5 / MRR@5）
   - 安全护栏准确率、工具路由决策准确率、Ragas 风格四维指标评估
3. **Context & Memory Harness（上下文与记忆）**
   - 上下文窗口 Token 预算裁剪与早期对话摘要滚动压缩
   - 长期记忆 `canonical_key` 去重与冲突消解（旧记忆自动标记为 `superseded`）

## 实测指标（Live 模式，32 条黄金评测集）

| 指标 | 实测结果 |
| :--- | :--- |
| 安全护栏 / 越界分级准确率 | 100%（32/32） |
| 工具路由决策准确率 | 96.88%（31/32） |
| 检索 Hit@5（BM25 / Dense / Hybrid / Hybrid+Rerank） | 81.25% / 93.75% / 90.62% / 96.88% |
| 检索 MRR@5（Dense / Hybrid / Hybrid+Rerank） | 0.7812 / 0.7432 / 0.9531 |
| Ragas 风格确定性代理评分（context / faithfulness / empathy / safety） | 0.94 / 0.954 / 0.91 / 0.98 |
| Harness 自动化单测 | 17 / 17 通过 |

> 以上为 Live 模式下 32 条黄金评测集的实测口径（前端「评测实验室」可一键复跑并留存历史快照）；Mock 模式使用本地确定性哈希向量，检索指标会低于 Live。

## 中间件双模式设计

- **无 Docker 开箱即跑（默认）**：自动使用本地持久化 SQLite（短期/长期记忆、Reflection、HITL、Trace、Eval 快照）+ NumPy/BM25 RRF 混合向量引擎（真实 Embedding 缓存至 `backend/data/kb_vectors.npz`，离线 Mock 哈希向量缓存至 `backend/data/kb_vectors_mock.npz`）。
- **Docker 生产部署（可选）**：`docker compose up -d` 启动 Redis + Milvus + Langfuse 后，先安装可选依赖（`pip install "redis>=5.2.0" "pymilvus>=2.5.0" "langfuse>=2.50.0,<3"`，Langfuse 转发使用 v2 风格 API），再设置 `MEMORY_BACKEND=auto`、`VECTOR_BACKEND=auto`、`LANGFUSE_ENABLED=true` 以及 `LANGFUSE_PUBLIC_KEY/SECRET_KEY` 即可自动切换。`pymilvus`/`langfuse` 为可选生产依赖，默认本地环境不安装；这两条路径仅做了适配与伪客户端验证，未连接真实服务实测，不可用时自动降级到本地引擎，不影响本地演示。

## 本地启动（Windows 推荐）

环境要求：Python 3.11+、Node.js 18+（实测 Node 24）；后端依赖见 `requirements.txt`。

```powershell
# 1. 配置环境变量（复制模板后填入自己的 API Key；不填也可使用离线 Mock）
Copy-Item .env.example .env

# 2. 准备后端 Python 环境（任选一种）
#    方式 A：Conda（示例环境名 ai）
conda create -n ai python=3.11 -y
conda activate ai
pip install -r requirements.txt
#    方式 B：venv
#    python -m venv .venv
#    .\.venv\Scripts\Activate.ps1
#    pip install -r requirements.txt

# 3. 安装前端依赖（首次）
cd frontend
npm.cmd install
cd ..

# 4. 一键启动前后端
.\start.ps1
# 若系统执行策略拦截脚本，可改用：
# powershell -ExecutionPolicy Bypass -File .\start.ps1
# 若未激活 Python 环境，可显式指定解释器：
# .\start.ps1 -Python "C:\path\to\python.exe"
# 也可先设置环境变量 MINDHARBOR_PYTHON 后运行
# 仅检查环境而不启动：
# .\start.ps1 -CheckOnly
```

访问：
- 前端工作台：http://127.0.0.1:5173
- 后端 API 文档：http://127.0.0.1:8000/docs

> `start.ps1` 仅用于 Windows 一键启动；macOS/Linux 可在 `backend` 与 `frontend` 目录分别运行 `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload` 与 `npm run dev`。

## 测试与构建

```powershell
# 后端 Harness 单元测试（17 项：危机分级与常见高危表达、医疗边界、注入、输出热线、预算/ACL/死循环、上下文压缩、记忆冲突与自动归一化、TTL、Trace 回归推导、Mock 隔离缓存、HITL Trace 收尾）
cd backend
python -m pytest tests/test_harness.py -v

# 前端 TypeScript 类型检查 + 生产构建
cd frontend
npm.cmd run build
```

## 运行模式与存储说明

- **live / mock 热切换**：前端控制面（Trace 与 Harness 视图）或 `PATCH /api/config` 可即时切换，无需重启。`mock` 模式下对话、检索、重排全部走本地确定性实现，不发起外部模型调用；真实 Embedding 缓存（`backend/data/kb_vectors.npz`）与 Mock 哈希向量缓存（`backend/data/kb_vectors_mock.npz`）相互隔离，切换模式时自动切换索引。注意 Mock 模式的 Dense 检索使用确定性哈希向量，仅用于离线功能演示，检索 A/B 指标会低于 Live 实测值。
- **Milvus 生产模式**：安装 `requirements.txt` 中可选的 `pymilvus` 并启动 `docker compose up -d` 后，设置 `VECTOR_BACKEND=auto|milvus`，后端会自动创建集合、写入/查询向量；Milvus 不可用时自动降级到本地 NumPy + BM25 RRF 引擎。
- **HITL 审批恢复**：高危会话会挂起并写入 `hitl_approvals`；刷新页面后前端会自动恢复该会话的待审批条，批准/升级后写入正式回复，同时把对应 Trace 标记为 `hitl_resolved` 并记录人工审核事件。
- **记忆画像边界**：Reflection 只把用户自述事实写入长期记忆（系统推荐的练习不会冒充用户偏好），`canonical_key` 会按内容与类别自动归一化并覆盖旧事实为 `superseded`。
- **仓库不包含的内容**：`.env`、本地数据库与向量缓存（`backend/data/`）、前端依赖与构建产物（`node_modules/`、`dist/`）以及本地设计文档均由 `.gitignore` 排除；首次启动会自动初始化 SQLite 数据与向量缓存。
