"""两段式检索问答：混合粗筛（向量 + BM25 融合）top-6 → LLM 精排 top-3 → 生成。"""
import sys

import chromadb

import rag_lib


def main():
    if len(sys.argv) < 2:
        print('用法：python ask_rerank.py "你的问题"')
        return
    question = sys.argv[1]

    # 入口规则：纯寒暄/身份类问题直接回复，不跑检索和重排
    if rag_lib.is_greeting(question):
        print(rag_lib.GREETING_REPLY)
        return

    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_collection(name="docs")
    print(f"已连接向量数据库，共 {collection.count()} 段")

    try:
        client = rag_lib.get_client()
    except RuntimeError as e:
        print(e)
        return

    # ① 粗筛：向量 + BM25 双路召回，RRF 融合取 top-6（宁可多拿不能漏）
    candidates = rag_lib.hybrid_retrieve(collection, question, top_n=6)
    print("\n—— ① 粗筛：混合检索的 6 段候选（RRF 融合分）——")
    for i, c in enumerate(candidates):
        print(f"[{i}] {c['score']:.3f} [{c['doc']}]  {c['text'][:60]}...")

    # ② 精排：LLM 按「能否回答问题」重排，取 top-3
    print("\n—— ② 精排：LLM 重排序后的前 3 ——")
    hits = rag_lib.rerank_llm(
        client, question, [(c["text"], c["score"]) for c in candidates], top_k=3
    )
    for text, score in hits:
        print(f"✓ {text[:60]}...")

    print("\n—— AI 回答 ——")
    answer = rag_lib.ask_llm(client, question, hits)
    print(answer)


if __name__ == "__main__":
    main()
