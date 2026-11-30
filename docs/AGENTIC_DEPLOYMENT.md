# Agentic RAG 1.5.0：独立部署

新增重排、证据检查、补检和统计 Fast Path，复用已有图谱与向量。原 `compose.yaml`、旧服务端口和数据库卷保持不变。

## 准备

- 已初始化的 Neo4j 样本库，包含评论、18个主题、384维向量及在线向量索引。数据不随代码提供，字段见 `DATA_FORMAT.md`。
- 已构建的 `filmreview-service:local` CPU基础镜像。首次在新机器构建基础镜像需要联网安装依赖；新版代码层本身不安装依赖。
- 本地 `filmreview-sbert` 文件夹（含 `local-source.json`）与 `bge-reranker-base` 文件夹（含 `download-manifest.json`）。SBERT必须与入库向量的revision一致，重排revision由配置固定。
- 私有 `.env` 中配置数据库凭据。开启答案生成才需要 DeepSeek 密钥。不要将 `.env`、模型和数据库上传仓库。

将 `agentic.env.example` 中需要的配置加入私有 `.env`。`AGENTIC_MODEL_ROOT` 指向同时包含上述两个模型文件夹的本机目录；容器只读挂载该目录，不自动下载。Windows建议将模型、工作目录和Docker数据位置放在数据盘。

## Docker 启动

当前main包含[条件检索与执行效率修复](RETRIEVAL_FIXES.md)。更新源码后需执行下面的构建命令，再重建API容器；仅重启旧镜像不会加载新代码。示例镜像名是本地构建标签，Git历史标签保持不变。

```bash
docker build --network=none --pull=false -f Dockerfile.agentic -t filmreview-agentic:1.5.0 .
docker compose -f compose.agentic.yaml up -d --no-build --pull never
```

独立项目名为 `filmreview-agentic`；只有API/UI，不运行数据初始化。默认通过 `host.docker.internal:17687` 访问已有数据库，可用 `AGENTIC_NEO4J_URI` 修改。Linux通过host-gateway映射访问宿主机，仍需自行确认数据库监听与防火墙范围。

- 界面：<http://127.0.0.1:18520/>
- API：<http://127.0.0.1:18020/docs>
- `/health`检查进程，`/ready`检查本地编码器、图谱数据和向量索引；不请求模型提供商。
- 会话写入 `var/agentic-container/sessions`；与原服务会话分开。

若本机Python实验进程已经占用18020/18520，先停止确认属于本项目的实验进程，或通过 `AGENTIC_API_PORT`、`AGENTIC_UI_PORT` 换用空闲端口。停止新版容器使用：

```bash
docker compose -f compose.agentic.yaml down
```

这不会停止另一个Compose项目下的原服务，也不删除数据库或模型。

## 生成开关与原生Python

默认 `AGENTIC_ALLOW_MODEL_CALLS=false`：确定性统计和本地检索可用，生成式回答会明确提示未开启。需要真实回答时，在自己的预算安排下设为true，再重建API/UI容器配置；这不是账户级费用封顶器，不应把端口直接暴露公网。

已有Python环境也可以运行 `python -m uvicorn service.agentic.api:app --port 18020`，再将 `API_BASE_URL` 设为该地址，运行 `streamlit run ui/agentic_entry.py --server.port 18520`。通过 `AGENTIC_EMBEDDING_PATH`、`AGENTIC_RERANKER_PATH` 设置本地模型路径。运行环境为Python 3.11与已锁定CPU依赖。

## 新版 MCP

新版入口独立于原 `mcp_server.py`，六个工具名称不变，`search_comments`已使用新重排、覆盖检查与共享修正预算。

```bash
python -m mcp_agentic --transport stdio
python -m mcp_agentic --transport http --port 18081
```

HTTP地址为 <http://127.0.0.1:18081/mcp>。依赖见 `requirements-mcp.txt`；容器代码层不额外安装MCP依赖，以上命令在具备该依赖的Python环境运行。任意兼容客户端可以列出六工具并调用；工具服务只读查询和本地推理，不调用生成模型。结果包含 `coverage`、`agentic.trace` 与请求预算；证据不足不代表全库不存在。

## 版本与效果

1.5.0是包含后续定向修复的发布代码。效果表属于2026-11-28冻结B0/U1配对；后续修复没有回填旧分数。部署验证、功能回归与效果评测分别记录，详见 `AGENTIC_RESULTS.md`。

本机内存紧张时，避免同时启动原生实验API、实验容器API和多个MCP模型进程。建议只保留一个实验API，MCP验收按传输方式顺序运行；CPU模型首用会加载，之后复用。

新版带电影筛选的向量查询先定位电影，再对全部符合条件的评论计算余弦相似度；不采用先取少量全局近邻再过滤。数据库单查询仍限10秒。

MCP启动时先预热编码器和重排器，再接受请求。首次加载需要等待，客户端宜允许启动等待；不要在机器内存不足时同时启动多个模型副本。
