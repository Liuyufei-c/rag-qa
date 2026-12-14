"""离线评测:检索质量(Hit@k / MRR)+ 生成质量(LLM 判分）+ 时延统计。

评测流程（对评测集里每个问题）：
1. 双路检索对照：纯向量 top-6 与 混合检索（向量+BM25,RRF 融合)top-6,对照打分；
2. Hit@k / MRR:预期答案所在文档是否进入前 k,进入则记录名次，漏检记 0;
3. 走完整链路（粗筛 → LLM 精排 top-3 → 生成），统计各环节时延；
4. LLM 判分：裁判模型对比生成回答与参考答案，输出 1/0。

结果输出到 docs/评测报告.md,可用于 README 展示与回归对比。
"""
import glob
import json
import re
import time
from datetime import date

import chromadb

import rag_lib

TEST_SET = "data/评测集.json"
REPORT = "docs/评测报告.md"
TOP_N = 6
DOC_COUNT = len(glob.glob("data/*.md"))
# 反事实实验开关：改成 "dense" 时端到端链路用纯向量粗筛，
# 用于对照"混合检索到底有没有必要"（检索指标两列不受影响，照常对照）
RETRIEVER = "hybrid"  # "hybrid" | "dense"


def dense_only_rank(collection, question, expect_docs, top_n=TOP_N):
    """纯向量检索:返回预期文档在结果中的名次(1 起），未命中返回 None。"""
    if not expect_docs:
        return None
    query_vec = rag_lib.embed_texts_local([question])[0]
    res = collection.query(query_embeddings=[query_vec], n_results=top_n)
    if not res["ids"]:
        return None
    docs = [(m or {}).get("doc_name", "") for m in res["metadatas"][0]]
    return next((i + 1 for i, d in enumerate(docs) if d in expect_docs), None)


def hybrid_rank(collection, question, expect_docs, top_n=TOP_N):
    """混合检索：同 dense_only_rank，但走向量 + BM25 双路召回。"""
    if not expect_docs:
        return None
    candidates = rag_lib.hybrid_retrieve(collection, question, top_n=top_n)
    return next(
        (i + 1 for i, c in enumerate(candidates) if c["doc"] in expect_docs), None
    )


def dense_retrieve(collection, question, top_n=TOP_N):
    """纯向量检索：返回结构与 hybrid_retrieve 一致，供反事实实验切换。"""
    query_vec = rag_lib.embed_texts_local([question])[0]
    res = collection.query(query_embeddings=[query_vec], n_results=top_n)
    out = []
    if res["ids"]:
        dists = res.get("distances") or [[]]
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], dists[0]
        ):
            out.append({
                "id": cid,
                "text": text,
                "score": round(1 - dist, 3),
                "doc": (meta or {}).get("doc_name", ""),
            })
    return out


def judge_answer(client, question, reference, answer):
    """LLM 判分:裁判模型判断生成回答是否正确回答了问题(1/0)。"""
    prompt = (
        "你是评测裁判。请判断「生成回答」是否正确回答了用户问题。\n"
        "以「参考答案」的要点为准：要点齐全且语义一致算正确；\n"
        "参考答案要求拒答时（资料未提及），生成回答明确表示资料里没有也算正确。\n"
        "只输出一个数字:1 表示正确,0 表示错误或答非所问。\n\n"
        f"问题：{question}\n"
        f"参考答案：{reference}\n"
        f"生成回答：{answer}"
    )
    resp = client.chat.completions.create(
        model=rag_lib.LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是严格的评测裁判，只输出数字 1 或 0。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    digits = re.findall(r"[01]", resp.choices[0].message.content)
    return digits[-1] == "1" if digits else False


def main():
    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_collection(name="docs")
    client = rag_lib.get_client()

    with open(TEST_SET, encoding="utf-8") as f:
        test_set = json.load(f)
    refuse_n = sum(1 for item in test_set if not item.get("docs"))
    covered_docs = {d for item in test_set for d in item.get("docs", [])}

    # 检索指标（两组对照：纯向量 vs 混合）
    stats = {
        "dense": {"hit1": 0, "hit3": 0, "hit6": 0, "mrr": 0.0, "n": 0},
        "hybrid": {"hit1": 0, "hit3": 0, "hit6": 0, "mrr": 0.0, "n": 0},
    }
    lat = {"retrieve": [], "rerank": [], "generate": []}
    correct = 0
    judged = 0
    keep_after_rerank = 0
    keep_n = 0
    rows = []

    print(f"评测集共 {len(test_set)} 题，端到端链路检索方式：{RETRIEVER}")
    print(f"开始评测（含 LLM 判分，约需几分钟）…\n")
    for i, item in enumerate(test_set, 1):
        q = item["question"]
        expect = item.get("docs") or []

        # ① 检索对照：有预期文档的题才计入分母；漏检（None）Hit 不得分、MRR 记 0，
        # 否则"整题漏检"比"找到但名次靠后"占优，指标失真
        rank_d = dense_only_rank(collection, q, expect)
        rank_h = hybrid_rank(collection, q, expect)
        for key, rank in (("dense", rank_d), ("hybrid", rank_h)):
            if not expect:
                continue
            s = stats[key]
            s["n"] += 1
            if rank is None:
                continue
            if rank <= 1:
                s["hit1"] += 1
            if rank <= 3:
                s["hit3"] += 1
            s["hit6"] += 1
            s["mrr"] += 1 / rank

        # ② 完整链路（粗筛 → LLM 精排 → 生成），计时；粗筛方式由 RETRIEVER 决定
        t0 = time.time()
        if RETRIEVER == "dense":
            candidates = dense_retrieve(collection, q, top_n=TOP_N)
        else:
            candidates = rag_lib.hybrid_retrieve(collection, q, top_n=TOP_N)
        t1 = time.time()
        hits = rag_lib.rerank_llm(
            client, q, [(c["text"], c["score"]) for c in candidates], top_k=3
        )
        t2 = time.time()
        answer = rag_lib.ask_llm(client, q, hits)
        t3 = time.time()
        lat["retrieve"].append(t1 - t0)
        lat["rerank"].append(t2 - t1)
        lat["generate"].append(t3 - t2)

        # ③ 精排保留：预期文档是否仍在精排后的 top-3 里
        if expect:
            keep_n += 1
            hit_texts = {text for text, _ in hits}
            text2doc = {c["text"]: c["doc"] for c in candidates}
            if any(text2doc.get(t) in expect for t in hit_texts):
                keep_after_rerank += 1

        # ④ LLM 判分
        ok = judge_answer(client, q, item["answer"], answer)
        judged += 1
        correct += ok

        fmt = lambda r: f"{r}" if r else "✗"
        rows.append(
            f"| {i} | {q} | {fmt(rank_d)} | {fmt(rank_h)} | {'✓' if ok else '✗'} |"
        )
        print(f"[{i}/{len(test_set)}] {q}  纯向量rank={rank_d} 混合rank={rank_h} 判分={'✓' if ok else '✗'}")

    # 汇总
    def summ(s):
        n = s["n"]
        return (
            f"{s['hit1']}/{n}", f"{s['hit3']}/{n}", f"{s['hit6']}/{n}",
            f"{s['mrr'] / n:.3f}" if n else "-",
        )

    d1, d3, d6, dmrr = summ(stats["dense"])
    h1, h3, h6, hmrr = summ(stats["hybrid"])
    d_miss = stats["dense"]["n"] - stats["dense"]["hit6"]
    h_miss = stats["hybrid"]["n"] - stats["hybrid"]["hit6"]
    acc = f"{correct}/{judged}({correct / judged:.0%})"
    keep = f"{keep_after_rerank}/{keep_n}" if keep_n else "-"
    avg = lambda key: f"{sum(lat[key]) / len(lat[key]):.2f} 秒" if lat[key] else "-"

    lines = [
        f"# RAG 系统离线评测报告({date.today().isoformat()})",
        "",
        f"- 评测集：[data/评测集.json](../data/评测集.json)，共 {len(test_set)} 题，覆盖 {len(covered_docs)} 份制度文档（库中共 {DOC_COUNT} 份）+ {refuse_n} 道拒答题（文档中无答案）",
        f"- 链路：{'混合粗筛 top-6(向量 + BM25,RRF 融合)' if RETRIEVER == 'hybrid' else '纯向量粗筛 top-6'} → LLM 精排 top-3 → glm-4-flash 生成",
        "",
        "## 一、检索质量：纯向量 vs 混合检索（同批问题对照）",
        "",
        "| 指标 | 纯向量 | 混合(向量 + BM25) |",
        "|---|---|---|",
        f"| Hit@1 | {d1} | {h1} |",
        f"| Hit@3 | {d3} | {h3} |",
        f"| Hit@6 | {d6} | {h6} |",
        f"| 漏检题数（前 6 名未找到） | {d_miss} | {h_miss} |",
        f"| MRR | {dmrr} | {hmrr} |",
        "",
        f"> Hit@k = 预期答案所在文档进入前 k 名的题目数(分母为全部有预期文档的题);MRR = 预期文档名次的倒数均值（名次越靠前越接近 1,未命中记 0)。",
        "",
        "## 二、端到端链路",
        "",
        f"- 答案准确率(LLM 判分):{acc}",
        f"- 精排后正确答案来源仍在 top-3 的比例：{keep}",
        f"- 平均时延：检索 {avg('retrieve')} / 重排 {avg('rerank')} / 生成 {avg('generate')}",
        "",
        "> 观察:重排(LLM 逐段打分)是当前链路的时延瓶颈,也是后续替换专用重排模型(bge-reranker)的主要动机。",
        "",
        "## 三、逐题明细(rank = 预期文档名次，✗ = 未进入前 6)",
        "",
        "| # | 问题 | 纯向量 rank | 混合 rank | 判分 |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n========== 评测汇总 ==========")
    print(f"Hit@1   纯向量 {d1}   混合 {h1}")
    print(f"Hit@3   纯向量 {d3}   混合 {h3}")
    print(f"Hit@6   纯向量 {d6}   混合 {h6}")
    print(f"MRR     纯向量 {dmrr}   混合 {hmrr}")
    print(f"漏检题数  纯向量 {d_miss}   混合 {h_miss}")
    print(f"答案准确率（LLM 判分）: {acc}")
    print(f"精排保留率: {keep}   平均时延: 检索 {avg('retrieve')} / 重排 {avg('rerank')} / 生成 {avg('generate')}")
    print(f"\n报告已写入 {REPORT}")


if __name__ == "__main__":
    main()
