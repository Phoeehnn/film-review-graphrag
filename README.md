# 影评知图 · Agentic RAG 问答与 LoRA 证据核验

![影评知图：影评建模、知识图谱、Agentic RAG 与 LoRA 证据核验](assets/cover.svg)

[![tests](https://github.com/Phoeehnn/film-review-graphrag/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Phoeehnn/film-review-graphrag/actions/workflows/tests.yml?query=branch%3Amain)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-Graph%20%2B%20Vector-4581C3?logo=neo4j&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)

**影评知图是一套基于知识图谱的 Agentic RAG 问答系统。** 用户既能问「这部电影有多少负面评论」，也能问「哪条评论嫌剧情单薄，却觉得演员撑起了整部片」。前者由图谱统计，后者要找出同一条影评里表达两种看法的原句。

系统将 12.4 万条中文影评的评分态度、预测情绪和讨论主题存入 Neo4j。检索后，**Agentic RAG** 检查证据是否覆盖问题，需要补查时沿用原先的电影和筛选条件。针对「只答中一半」的评论，项目还用 **LoRA SFT** 微调 Qwen，离线验证它能否逐个条件作判断，并指出依据在哪一句。

**123,693 条评论 · 156 部电影 · 176,650 个节点 · 618,436 条关系**<br>
**18 个主题 · 3 类评分态度 · 7 类预测情绪 · 384 维共享语义向量**

**Agentic RAG** · 在同一组 20 道挑战题上，严格完成率从 **50% 提至 85%**（已有混合检索 → Agentic RAG）。[配对评测](docs/AGENTIC_RESULTS.md)<br>
**LoRA 后训练** · 在 8 部留出电影的 64 项判断中，标签与依据句同时正确 **29 → 43 项**（原版 Qwen → LoRA）。[后训练实验](docs/POSTTRAINING.md)

[Agentic RAG](#agentic-rag检索之后继续检查证据) · [LoRA 后训练](#领域后训练让评论同时答中两个条件) · [核心设计](#核心设计) · [完整技术流程](#完整技术流程) · [应用场景](#应用场景) · [运行界面](#运行界面) · [评测结果](#评测结果) · [本地运行](#本地运行)

## Agentic RAG：检索之后，继续检查证据

命中 **Fast Path** 的统计题直接执行参数化图查询，无需调用大模型。查找具体观点时，系统用 **BGE 重排器** 在 CPU 上为候选评论排序，再检查评论数量、电影范围，以及多个条件是否落在同一条评论上。

证据不足时，混合检索和 Agent 可在原范围内补检，只对新增候选打分。如果仍凑不齐所需证据，回答会说明已找到多少、还缺什么。六工具 Agent 与 MCP 的 `search_comments` 共用这套检索流程。

两套流程使用同一模型回答全部 76 道题，达到严格完成标准的题数从 **55 道增至 57 道**，总 token 用量减少 **32.31%**。其中 4 道命中 Fast Path 的统计题，两组均完整作答，模型调用 **8 → 0 次**，平均引擎耗时 **3.09 → 0.10 秒**。质量评分采用 AI 初评与人工抽查。[配对评测与分组结果](docs/AGENTIC_RESULTS.md)

![七阶段编排、Fast Path、工具与有界补检](assets/architecture-agentic.svg)

[启动新版](docs/AGENTIC_DEPLOYMENT.md) · [五分钟演示](docs/AGENTIC_DEMO.md) · [聚合数据](results/agentic-2026-11-28/summary.json) · [条件补检与增量重排](docs/RETRIEVAL_FIXES.md)

## 领域后训练：让评论同时答中两个条件

一条只夸演技的评论，也可能在「剧情单薄、演员撑起电影」的搜索中排得很高。用同题难负例微调 BGE 后，两批新电影上的排序表现与基座持平。于是把监督目标细化到**每个条件及其依据句**。用 164 项单条件样本对 **Qwen2.5-1.5B-Instruct** 做 LoRA SFT，在注意力的 Q、V 投影上更新约 **109 万个参数**。模型学习判断「支持／相反／证据不足」，有依据时还要给出原句编号。

在 20 道历史检索题的同一批候选中，将两个条件都获支持的评论前置，前五条完全相关的比例（严格 P@5）从通用 BGE 排序的 **38%** 提至 **43%**。给原版 Qwen 相同的逐题前置名额，它也能达到 **42%**。这组离线对照同时检验了微调权重和筛选策略。[训练方法与消融结果](docs/POSTTRAINING.md) · [LoRA SFT 训练代码](experiments/posttraining/train_verifier.py)

## 核心设计

| 设计 | 具体做法与价值 |
|---|---|
| **低标注成本的双层情感建模** | 星级映射保留用户显式态度；对 **10,000 条**评论做 NLI 零样本伪标注，再以 **386 维特征 + LightGBM** 扩展到全量评论，分别表达“给了什么评价”与“文字呈现什么情绪”。 |
| **一次嵌入，多任务共享** | 同一套 **123,693 × 384** 维 SBERT 向量复用于情绪扩展、BERTopic 主题发现与在线语义检索，离线建模产物直接参与在线服务。 |
| **多维信息融合的知识图谱** | 以评论为中枢，把电影、用户关联、**18 个主题**与双层标签组织为 **6 类实体、5 类关系**，保留获赞、预测置信度及一致性信息，支持跨维度查询与证据下钻。 |
| **可解释的检索与推理路径** | 图谱计算数量、比例和排名；向量寻找语义相近的观点；RRF 融合评论候选，统计行单独保留。回答可追溯到 Cypher、统计行、评论 ID 与实际图关系。 |
| **具备执行约束的 Agent 服务** | 六工具调用、严格参数校验、会话条件管理、逐次只读检查与 EXPLAIN、有界重写和调用预算，通过 FastAPI / SSE、Docker Compose 与 MCP 交付。 |

## 完整技术流程

![数据处理、共享嵌入、双层情感、主题建模、知识图谱与在线问答](assets/modeling-pipeline.svg)

### 双层情感：同时保留评分态度与文本情绪

评分层将 1–2 星、3 星、4–5 星分别映射为负面、中性、正面。情绪层使用 mDeBERTa 的 NLI 零样本分类生成伪标签，以 SBERT 向量、星级和文本长度训练 LightGBM，输出喜爱、感动、惊喜、中性、失望、愤怒、厌恶七类预测。

两层分别存储，支持查询“评分中性、但文字被预测为愤怒”的评论，也保留两层不一致的样本用于核查。**显式评分与预测标签都有来源，模型输出可检查、可替换。**

### 主题发现：把自由表达转化为分析维度

BERTopic 通过 UMAP、HDBSCAN 与关键词表示发现讨论主题，经嵌入相似度重分配、主题合并和人工命名，形成演技评价、剧情叙事、性别议题、战争与反战等 **18 个维度**。模型选型包含 LDA 对照；情绪扩展包含不同模型配置与特征消融。

![18个主题的样本评论分布](assets/topic-distribution.svg)

<details>
<summary>查看主题语义空间</summary>

![主题嵌入的 t-SNE 二维投影](assets/topic-clusters.png)

颜色表示不同主题，二维投影展示评论在语义空间中的分布。[建模方法与参数](docs/MODELING.md)

</details>

### 图谱建模：从聚合结论下钻到证据

![以评论为中枢的六类实体和五类关系](assets/graph-schema.svg)

例如分析“某电影在剧情叙事主题下的负面评价”，可以沿 `Movie ← Comment → Topic` 定位讨论范围，再通过 `Comment → Sentiment / Emotion` 计算分布，最后按获赞或条件返回对应评论。**同一张图同时支持全样本聚合与评论粒度追溯。**

[建模方法与参数](docs/MODELING.md) · [图谱及服务设计](docs/PROJECT_DESIGN.md) · [公开汇总数据](results/modeling/summary.json)

## 应用场景

围绕电影相似性、争议定位、隐性负面线索、双层一致性、情绪与获赞关联、指定片单对比、用户互动及时间趋势开展 **8 类分析场景验证**。

| 场景 | 关注的问题 | 可核对的依据 |
|---|---|---|
| **口碑诊断** | 负面评价集中在哪些主题？ | 电影 × 主题 × 评分态度的统计及代表评论 |
| **隐性负面线索** | 评分中性的评论中，哪些被预测为负面情绪？ | Star 条件、Emotion 预测、置信度及对应评论 |
| **电影对比与发现** | 哪些电影的讨论结构接近？ | 18 维主题比例余弦、主题与情绪分布 |
| **互动与趋势分析** | 不同情绪的获赞表现、口碑随时间的变化如何？ | 获赞聚合、日期分组及图关系 |
| **语义检索与连续追问** | 找到表达某种感受的观点，再限定电影、主题或情感 | 评论证据 ID、本轮生效条件与查询轨迹 |

以上统计针对历史分层样本，情绪属于模型预测；题材对比采用明确片单，评论主题不充当电影题材标签。[场景与查询路径](docs/PROJECT_DESIGN.md)

## 运行界面

![影评知图真实首页](assets/home-demo.png)

*直接输入问题、点击示例，或切换到 Agent 助手。*

<details>
<summary>查看真实统计问答与 Agent 工具调用</summary>

### 图谱统计

![统计问答与数据库聚合依据](assets/statistics-demo.png)

图谱模式的回答与统计依据：样本评论数、平均星级及实际聚合行。

### Agent 工具调用

![Agent 概览工具执行记录](assets/agent-demo.png)

`get_movie_overview` 的参数、执行状态和证据编号随答案一起保留。

真实运行界面展示统计依据与工具执行轨迹。

</details>

<details>
<summary>查看在线服务架构与执行约束</summary>

![直接问答、会话状态、Agent和共享检索证据层](assets/architecture.svg)

- **自动分工**：规则路由选择 graph / vector / hybrid，支持强制模式对照；统计与语义证据保留各自口径。
- **会话状态**：固定条件、历史摘要和真实结果序号分开管理，支持继承、修改与撤销。
- **Agent 执行**：六个工具共享 Pydantic 校验；最多五轮模型调用、十次工具执行，保留工具轨迹。
- **查询约束**：每次生成与重写均检查单句只读、范围、LIMIT 与 EXPLAIN；最多两次重写，查询超时 10 秒。
- **工程交付**：FastAPI 通过 SSE 推送问答进度、证据与最终结果，MCP 客户端可调用六个工具。

[安全设计](docs/SECURITY.md) · [MCP 与 Redis](docs/MCP_AND_REDIS.md)

</details>

## 评测结果

![融合问答、Agent与连续追问的评测结果](assets/evaluation-highlights.svg)

**三路问答与 Agent 评测（冻结 v1.4.1）** 在同一组 56 题中，融合严格完成率为 **80.36%**，图谱为 71.43%。Agent 的 20 道任务各运行三次，共完成 **54/60 次**，其中 **18 道连续三次成功**。

固定题集共 **630 项真实任务**，覆盖检索问答、Agent、查询重写预算及多轮对照；其中 **518 份答案**纳入综合评分，采用 AI 辅助评分与作者审核。离线回归覆盖查询安全、会话、SSE、工具执行与补检后的证据覆盖，运行记录见 [GitHub Actions](https://github.com/Phoeehnn/film-review-graphrag/actions/workflows/tests.yml)。

[项目评测与数据](docs/RESULTS.md) · [可核对的聚合数据](results/v1.4.1/summary.json)

## 技术栈

**建模与知识层：** Sentence-BERT · mDeBERTa / NLI · LightGBM · BERTopic · UMAP · HDBSCAN · LDA · Neo4j 5<br>
**领域后训练与评测：** PyTorch · Transformers · PEFT LoRA · 指令 SFT · BGE 成对排序 · 严格 P@5<br>
**大模型与服务层：** Python 3.11 · DeepSeek · Function Calling · FastAPI / SSE · Streamlit · Docker Compose · MCP · Redis · pytest

## 本地运行

### 运行服务

**体验 Agentic RAG** 请按[独立部署指南](docs/AGENTIC_DEPLOYMENT.md)启动，界面端口为 `18520`，API 端口为 `18020`。默认可用本地检索和模板统计，生成式回答需配置 DeepSeek 密钥并开启 `AGENTIC_ALLOW_MODEL_CALLS`。

以下命令启动基础 GraphRAG 服务。

需要 Docker Desktop，以及 [数据格式](docs/DATA_FORMAT.md) 中的 CSV、评论向量和预处理文件。数据不随仓库提供；代码供阅读与展示，暂未添加许可证。

1. 将 `.env.example` 复制为 `.env`，填入数据库密码与 DeepSeek API 密钥。
2. 放置规定的数据文件。
3. 在仓库根目录执行：

```bash
docker compose up --build -d
```

启动完成后，在**运行 Docker 的这台电脑**打开：

| 入口 | 本机地址 |
|---|---|
| 问答界面 | `http://localhost:18501` |
| API 交互文档 | `http://localhost:18000/docs` |

这些是本地服务地址，不是在线演示站点；未启动服务时无法访问。详细操作见 [使用指南](docs/USER_GUIDE.md)。

### 运行测试

使用 Python 3.11 创建并激活虚拟环境，然后执行：

```bash
python -m pip install torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

安装依赖和首次下载模型需要网络；单元测试不调用付费模型。完整问答服务需要 DeepSeek API。[测试说明](docs/TESTING.md)

## 文档

[使用指南](docs/USER_GUIDE.md) · [建模方法](docs/MODELING.md) · [图谱与系统设计](docs/PROJECT_DESIGN.md) · [评测报告](docs/RESULTS.md) · [数据格式](docs/DATA_FORMAT.md) · [查询安全](docs/SECURITY.md)
