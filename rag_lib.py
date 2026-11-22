"""RAG 核心逻辑：切块、嵌入、检索（向量 + BM25 混合）、精排、生成。"""
import json
import math
import os
import re
from collections import Counter

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
LLM_MODEL = "glm-4-flash"
EMBED_MODEL = "embedding-3"  # v1~v3 使用的 API 嵌入模型
LOCAL_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"  # v4+ 使用的本地嵌入模型


def get_client():
    """创建 OpenAI 兼容客户端，API key 从 .env 读取。"""
    key = os.getenv("ZHIPU_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "还没配置 API key：请把 .env.example 复制一份改名为 .env，\n"
            "然后去 https://open.bigmodel.cn 注册登录 -> 右上角「API 密钥」-> 新建密钥，\n"
            "把 key 粘贴到 .env 文件里。"
        )
    return OpenAI(api_key=key, base_url=BASE_URL)


def split_text(text, chunk_size=500, overlap=50):
    """切块：每段最多 chunk_size 字，段间重叠 overlap 字，避免语义被切断在边界上。"""
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def embed_texts(client, texts):
    """调用 API 把文字转为向量（v1~v3 使用，已由 embed_texts_local 取代）。"""
    vectors = []
    for text in texts:
        resp = client.embeddings.create(model=EMBED_MODEL, input=text)
        vectors.append(resp.data[0].embedding)
    return vectors


_local_embedder = None


def get_local_embedder():
    """懒加载本地嵌入模型：加载一次后复用，避免每次请求重复加载。"""
    global _local_embedder
    if _local_embedder is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("FASTEMBED_CACHE_PATH", "./.model_cache")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        _local_embedder = TextEmbedding(LOCAL_EMBED_MODEL)
    return _local_embedder


def embed_texts_local(texts):
    """本地模型嵌入（bge-small-zh-v1.5，512 维）：零 API 成本、离线、毫秒级。"""
    model = get_local_embedder()
    return [vec.tolist() for vec in model.embed(texts)]


def cosine_similarity(a, b):
    """余弦相似度：a·b / (|a|·|b|)，取值 -1~1，越接近 1 越相似。"""
    a = np.asarray(a)
    b = np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def retrieve(index, query_vec, k=3):
    """线性扫描找出与问题最相似的 k 段（v1 实现，v2 起由 chromadb 取代）。"""
    scored = []
    for i, vec in enumerate(index["vectors"]):
        score = cosine_similarity(query_vec, vec)
        scored.append((score, i))
    scored.sort(reverse=True)
    return [(index["chunks"][i], score) for score, i in scored[:k]]


def build_qa_prompt(question, contexts):
    """拼接问答提示词；「只根据资料回答」是减少幻觉的关键约束。"""
    context_text = "\n\n".join(f"[资料{i + 1}] {text}" for i, (text, _) in enumerate(contexts))
    return (
        "你是一个文档问答助手。请只根据下面的资料回答用户的问题；"
        "如果资料中没有答案，就直说「资料里没有提到」，不要编造。\n\n"
        f"{context_text}\n\n问题：{question}"
    )


def ask_llm(client, question, contexts):
    """基于检索资料生成回答（一次性返回）。"""
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的文档问答助手，只根据给定资料回答。"},
            {"role": "user", "content": build_qa_prompt(question, contexts)},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content


def ask_llm_stream(client, question, contexts):
    """同 ask_llm，但以流式方式逐片段产出（配合 SSE 实现打字机效果）。"""
    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的文档问答助手，只根据给定资料回答。"},
            {"role": "user", "content": build_qa_prompt(question, contexts)},
        ],
        temperature=0.3,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def rerank_llm(client, question, candidates, top_k=3):
    """LLM 精排（RankGPT 思路）：按「能否回答问题」对候选段落打分排序。

    embedding 相似度只能衡量整体语义相似性，无法判断段落能否真正回答问题，
    因此粗筛之后需要精排。candidates 为 [(文本, 相似度), ...]，返回重排后的前 top_k 个。
    """
    candidates_text = "\n\n".join(
        f"[{i}] {text}" for i, (text, _) in enumerate(candidates)
    )
    prompt = (
        "下面有若干段资料（编号从 0 开始）和一个用户问题。\n"
        "你的任务：判断每段资料与问题的相关程度，并按相关度从高到低排序。\n"
        "要求：\n"
        "1. 先逐段给出 0-10 的相关度分数和一句话理由；\n"
        "2. 最后一行只输出排序结果：按相关度从高到低排列的编号列表，"
        "用方括号包裹，例如 [2, 0, 5]，除此之外不要输出任何内容。\n\n"
        f"{candidates_text}\n\n问题：{question}"
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个检索排序助手，按用户要求的格式输出。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    answer = resp.choices[0].message.content
    # 解析策略：优先取最后一行里的编号；模型偶尔会输出 [1] [5] [0] 这种
    # "每行一个编号"的格式漂移（实测出现过），因此把该行所有方括号组
    # 内的数字按出现顺序展平；最后一行没有编号时退回全文字符提取。
    last_line = answer.strip().splitlines()[-1] if answer.strip() else ""
    if re.search(r"\[[\d,\s]+\]", last_line):
        nums = [int(n) for grp in re.findall(r"\[[\d,\s]+\]", last_line)
                for n in re.findall(r"\d+", grp)]
    elif re.search(r"\[[\d,\s]+\]", answer):
        nums = [int(n) for grp in re.findall(r"\[[\d,\s]+\]", answer)
                for n in re.findall(r"\d+", grp)]
    else:
        nums = [int(n) for n in re.findall(r"\d+", answer)]
    # 去重 + 越界过滤，保持模型给出的顺序
    picked = []
    seen = set()
    for i in nums:
        if i not in seen and 0 <= i < len(candidates):
            seen.add(i)
            picked.append(i)
    if not picked:
        picked = list(range(min(top_k, len(candidates))))
    # 编号不足 top_k 时，用原顺序中未选中的段落补齐（召回兜底，防止丢答案）
    if len(picked) < top_k:
        picked += [i for i in range(len(candidates)) if i not in seen][: top_k - len(picked)]
    return [candidates[i] for i in picked[:top_k]]


def save_index(index, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)


def load_index(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# BM25 关键词检索（手写 Okapi BM25，零第三方依赖）与混合检索
# ---------------------------------------------------------------------------

def tokenize(text):
    """中文分词（无词典依赖）：英文/数字按词切分，中文按二字组（bigram）切分。

    中文不像英文有天然空格分词，二字组是无词典分词的常用做法：
    「试用期最长是多久」→ 试用/用期/期最/最长/长是/是多久（"是多久"内滑窗出 是多/多久）。
    二字组保留了词序信息，BM25 关键词匹配时召回更稳。
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)  # 英文/数字词
    for seg in re.findall(r"[一-鿿]+", text):  # 连续汉字段
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens += [seg[i:i + 2] for i in range(len(seg) - 1)]
    return tokens


class Bm25:
    """手写 Okapi BM25 检索器（k1=1.5, b=0.75）。

    与向量检索互补：向量看整体语义（「离职补偿」和「辞退赔偿」语义相近也能命中），
    BM25 看精确关键词（问题里出现「年假」就一定能找回含「年假」的段）。
    索引序列化到 JSON：{chunk_id: {"tokens": [...], "doc": 文档名}}，
    df / avgdl 等统计量加载时全量重算（O(总词数)，个人知识库毫秒级）。
    """

    def __init__(self):
        self.docs = {}  # chunk_id -> {"tokens": [...], "doc": doc_name}
        self.df = Counter()
        self.n = 0
        self.avgdl = 0.0

    def refresh_stats(self):
        """重算文档频率 df 与平均文档长度 avgdl。"""
        self.df = Counter()
        total_len = 0
        for entry in self.docs.values():
            for t in set(entry["tokens"]):
                self.df[t] += 1
            total_len += len(entry["tokens"])
        self.n = len(self.docs)
        self.avgdl = total_len / self.n if self.n else 0.0

    def add_chunks(self, ids, texts, doc_name):
        for cid, text in zip(ids, texts):
            self.docs[cid] = {"tokens": tokenize(text), "doc": doc_name}

    def remove_chunks(self, ids):
        for cid in ids:
            self.docs.pop(cid, None)

    def score(self, query):
        """Okapi BM25 打分：返回 {chunk_id: 分数}。

        score(q, d) = Σ idf(t) · f(t,d)·(k1+1) / (f(t,d) + k1·(1-b+b·dl/avgdl))
        - idf：词越稀有权重越高；f：词频饱和（出现 10 次不会给 10 倍分）；
        - dl/avgdl：段落越长越稀释，惩罚超长段落。
        """
        k1, b = 1.5, 0.75
        scores = {}
        for cid, entry in self.docs.items():
            tf = Counter(entry["tokens"])
            dl = len(entry["tokens"])
            s = 0.0
            for t in set(tokenize(query)):
                if t not in tf:
                    continue
                df_t = self.df.get(t, 0)
                idf = math.log((self.n - df_t + 0.5) / (df_t + 0.5) + 1)
                f = tf[t]
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
            scores[cid] = s
        return scores

    def score_top(self, query, k):
        """按分数降序取前 k 个（只保留分数 > 0 的命中段）。"""
        ranked = sorted(self.score(query).items(), key=lambda x: x[1], reverse=True)
        return [(cid, s) for cid, s in ranked[:k] if s > 0]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"docs": self.docs}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        bm = cls()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                bm.docs = json.load(f)["docs"]
        bm.refresh_stats()
        return bm


def rrf_fuse(ranked_lists, k=60):
    """倒数排名融合（Reciprocal Rank Fusion）：score = Σ 1/(k + rank)，rank 从 1 起。

    向量距离和 BM25 分数不在同一量纲、无法直接相加，RRF 只关心「排名」：
    两路都排得靠前的段自然获得最高融合分。无需调权重，k=60 是业界常用经验值。
    ranked_lists 为 [[chunk_id, ...], ...]，返回 [(chunk_id, 融合分), ...] 降序。
    """
    fused = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def hybrid_retrieve(collection, question, top_n=6, bm25_path="bm25_index.json"):
    """混合检索：稠密向量 + BM25 双路各召回 top_n，RRF 融合后取 top_n。

    返回 [{"id", "text", "score", "doc"}, ...]，score 为 RRF 融合分。
    """
    # 路 1：稠密向量（本地嵌入 + chroma HNSW）
    query_vec = embed_texts_local([question])[0]
    res = collection.query(query_embeddings=[query_vec], n_results=top_n)
    dense_ranked = res["ids"][0] if res["ids"] else []

    # 路 2：BM25 关键词
    bm25 = Bm25.load(bm25_path)
    sparse_ranked = [cid for cid, _ in bm25.score_top(question, top_n)]

    fused = rrf_fuse([dense_ranked, sparse_ranked])[:top_n]

    # 组装文本与来源：向量结果里已有的直接用，BM25 独有命中再单独查 chroma
    id2info = {}
    if res["ids"]:
        for cid, text, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
            id2info[cid] = (text, (meta or {}).get("doc_name", ""))
    missing = [cid for cid, _ in fused if cid not in id2info]
    if missing:
        got = collection.get(ids=missing)
        for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            id2info[cid] = (text, (meta or {}).get("doc_name", ""))

    out = []
    for cid, score in fused:
        text, doc = id2info.get(cid, ("", ""))
        out.append({"id": cid, "text": text, "score": round(score, 3), "doc": doc})
    return out
