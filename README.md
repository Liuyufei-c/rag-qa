# RAG 智能问答系统

一个 **RAG（检索增强生成）** 文档问答系统：基于 FastAPI + chromadb 搭建，核心检索环节（Okapi BM25、RRF 融合、评测指标）从零手写。把公司制度知识库的 8 份文档建成向量库 + BM25 关键词索引，用户提问后经过**混合检索 → LLM 精排 → 流式生成**，在网页上像 ChatGPT 一样逐字回答，并展示思考过程与参考来源。附带**增量索引**与**离线评测**（Hit@k / MRR / LLM 判分）。

![网页截图](docs/screenshot.png)

## ✨ 亮点

- 📈 **量化评测**：自建 21 题评测集（覆盖全部 8 份文档 + 2 道拒答题），Hit@1/3/6、MRR、漏检数、LLM 判分、各环节时延，报告见 [docs/评测报告.md](docs/评测报告.md)；完整 badcase 拆解见 [docs/优化记录.md](docs/优化记录.md)
- **混合检索**：BM25 关键词（手写 Okapi BM25，零依赖）+ 稠密向量双路召回，RRF 倒数排名融合取 top-6，互补"语义像"与"关键词准"（实测"2N"类缩写查询：纯向量整题漏检、混合 rank2 兜住）
- **增量索引**：chunk 元数据记录文档 MD5 hash，重建时未变化的文档直接复用、变化的只删旧建新、缺失的自动删除（新增/修改/删除三条路径均已验证）
- **两段式精排**：混合粗筛 top-6（保召回率）→ LLM 精排 top-3（保精度），RankGPT 式打分排序 + 格式漂移兜底解析
- **嵌入本地化**：bge-small-zh-v1.5（fastembed + ONNX Runtime，512 维），建库/检索零 API 成本、离线可用
- **流式体验**：FastAPI + SSE 打字机式输出，前端展示思考过程（含每步耗时）、候选段落与来源文档、自动滚动
- **防幻觉**：提示词约束"只根据资料回答，没有就直说"，评测集中"文档里没有的问题"会如实拒绝
- **入口分层**：寒暄/身份类问题（"你是谁"等）在入口用规则直接拦截回复，不跑检索重排、零 API 成本秒回；规则漏判的由生成提示词兜底

## 🏗️ 架构

```
                       文档（.md，可多个）
                            ↓ 切块（500字/块，50字重叠）
              ┌─────────────┴─────────────┐
     本地嵌入 bge-small-zh-v1.5      手写 BM25 关键词索引
       （512 维，离线毫秒级）         （二字组分词，Okapi）
              ↓                             ↓
       chromadb 向量库                bm25_index.json
       （HNSW 索引）                （随建库增量更新）
              ↓                             ↓
 用户问题 → 向量召回 top-6 ──┐     ┌── BM25 召回 top-6
                             ↓     ↓
                      RRF 融合 top-6
                             ↓ ② LLM 精排 top-3（RankGPT）
             glm-4-flash 流式生成 → SSE 推流 → 浏览器打字机输出
```

## 🔄 迭代路线（v1 → v7）

| 版本 | 改动 | 解决的问题 |
|---|---|---|
| v1 | JSON 存向量 + 余弦相似度线性扫描 | 跑通 RAG 最小闭环 |
| v2 | chromadb 向量库 + HNSW | 检索从 O(N) 到毫秒级，支持海量文档 |
| v3 | 两段式检索：向量粗筛 + LLM 精排 | 向量相似度排不准（亲眼见过无关块排第一），重排兜底 |
| v4 | 本地 embedding 替换 API 嵌入 | 嵌入零成本、离线、毫秒级；换模型需全量重建索引 |
| v5 | FastAPI + SSE 网页版 | CLI 变产品：流式输出、思考过程、自动滚动 |
| v6 | BM25 混合检索（RRF 融合）+ 增量索引（文档 hash）+ 离线评测 | 缩写/关键词类查询召回不稳；全量重建浪费算力；改动效果无法量化 |
| v7 | 寒暄入口拦截 + 文档扩到 8 份、评测集扩到 21 题 + 评测脚本反事实开关 | 寒暄问题白跑检索重排；评测题型单一、看不出混合检索价值 |

## 🚀 快速开始

```bash
# 1. 安装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 配置 API key（仅"重排序"与"生成回答"两步调用 LLM，建库与检索全本地）
#    把 .env.example 复制为 .env，填入智谱 key：https://open.bigmodel.cn
#    （建库和检索完全离线，不需要 key 也能建库）

# 3. 建库（本地嵌入，秒级完成；不传参自动扫描 data/*.md，重复运行增量跳过未变化的文档）
.venv\Scripts\python.exe build_db.py

# 4. 启动网页
.venv\Scripts\python.exe webapp.py
# 浏览器打开 http://127.0.0.1:8000
# 接口文档自动生成在 http://127.0.0.1:8000/docs
```

命令行版也可以使用（历史版本，用于对照）：

```bash
.venv\Scripts\python.exe ask_db.py "试用期最长是多久？"     # v2 向量数据库检索（无精排）
.venv\Scripts\python.exe ask_rerank.py "试用期最长是多久？" # v3+ 混合检索 + 精排 + 本地嵌入
```

离线评测（检索指标本地跑通，LLM 判分需配置 key）：

```bash
.venv\Scripts\python.exe eval_retrieval.py                  # 跑 21 题评测集，输出 docs/评测报告.md
```

## 🧰 技术栈

| 层 | 选型 |
|---|---|
| 嵌入 | BAAI/bge-small-zh-v1.5（fastembed + ONNX Runtime） |
| 向量库 | chromadb（持久化 + HNSW，cosine 空间） |
| 关键词检索 | 手写 Okapi BM25（中文二字组分词，零第三方依赖） |
| 召回融合 | RRF 倒数排名融合（k=60） |
| 精排 | 智谱 glm-4-flash（RankGPT 式逐段打分排序） |
| 生成 | 智谱 glm-4-flash（OpenAI 兼容接口，流式） |
| 评测 | 自建评测集：Hit@1/3/6、MRR、LLM 判分、时延统计 |
| Web | FastAPI + SSE + 原生 HTML/JS（无前端框架） |

## 📁 项目结构

```
rag-qa/
  data/                 文档库（换成你自己的 .md 即可）+ 评测集
  rag_lib.py            核心逻辑：切块/嵌入/BM25/混合检索/精排/生成
  build_db.py           增量建库（文档 hash 判断变更，同步更新向量库与 BM25 索引）
  eval_retrieval.py     离线评测（Hit@k/MRR/LLM 判分/时延，输出 docs/评测报告.md）
  webapp.py             FastAPI 网页服务（/ask 走 SSE 流式）
  static/index.html     前端：聊天界面 + 思考过程 + 自动滚动
  ask_db.py / ask_rerank.py         命令行版 v2/v3（迭代遗迹，v1 见 git 历史）
  requirements.txt      依赖清单
  .env.example          API key 模板（.env 已 gitignore，密钥不上传）
```

## ❓ 常见问题

- **使用流程是怎样的？** 先运行 `build_db.py` 建库（切块 → 本地嵌入 → 存入 chromadb + 构建 BM25 索引），再通过 `webapp.py`（网页版）或 `ask_rerank.py`（命令行版）提问：向量/BM25 双路召回 top-6 → RRF 融合 → LLM 精排 top-3 → 流式生成回答；寒暄/身份类问题在入口被规则拦截、直接回复，不查资料
- **文档更新后如何生效？** 重新运行 `build_db.py`：脚本按文档内容 MD5 判断变更，未变化的文档直接复用、变化的只删旧建新、data/ 中已删除文件的自动移除，无需全量重建；每个块带来源文档名，答案可追溯到出处
- **为什么建库离线、提问却需要 API key？** 嵌入（本地模型）与 BM25 建索引都零成本、离线可用；只有"重排序"与"生成回答"两个环节调用 LLM API（glm-4-flash）
- **评测怎么跑？** 运行 `eval_retrieval.py`，对评测集每题双跑"纯向量 vs 混合检索"对照 Hit@k/MRR，再走完整链路做 LLM 判分与时延统计，报告输出到 `docs/评测报告.md`

## 🎯 后续计划

- [ ] 专业重排模型 bge-reranker 替换 LLM 精排（当前精排仍偶有误判，见优化记录案例 4）
- [ ] 相似度阈值 + 拒答策略（低于阈值直接回复"未找到相关资料"）
- [ ] PDF 解析（真实业务文档）
- [x] 自建离线评测（Hit@k / MRR / LLM 判分 + 21 题回归集）→ 下一步引入 RAGAS 框架做忠实度/相关性多维度评测
- [ ] 多轮对话与查询改写（上下文记忆）
