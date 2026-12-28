import os
import time
import httpx
import chromadb
from dotenv import load_dotenv
from fastembed.rerank.cross_encoder import TextCrossEncoder

load_dotenv()

DB_DIR = "chroma_db"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-20b"
SCORE_THRESHOLD = 0.0  # Cross-encoder logit cutoff (< 0.0 means off-topic)


class PolicyRAG:
    def __init__(self):
        client = chromadb.PersistentClient(path=DB_DIR)
        self.collection = client.get_collection(name="policy_docs")
        self.reranker = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")

    def _call_llm(self, question: str, context: str) -> str:
        if not GROQ_API_KEY:
            raise ValueError("Missing GROQ_API_KEY in .env file.")

        system_prompt = (
            "You are a strict Policy & Compliance QA assistant. "
            "Answer ONLY using the provided context chunks. "
            "Cite sources inline like [Filename | Page X]. "
            "If the context does not contain the answer, reply: "
            "'Insufficient evidence in the indexed policy documents.'"
        )

        payload = {
            "model": GROQ_MODEL,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        }

        for attempt in range(4):
            resp = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json=payload,
                timeout=30.0,
            )
            if resp.status_code == 429:
                wait = float(resp.headers.get("retry-after", 10 * (attempt + 1)))
                print(f"    [Rate limit hit — waiting {wait:.0f}s before retry...]")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        raise RuntimeError("Groq API rate limit persisted after 4 retries.")

    def ask(self, question: str, use_gate: bool = True) -> dict:
        start = time.perf_counter()

        # 1. Vector retrieval (grab 10 candidates if reranking, else top 3)
        n_fetch = 10 if use_gate else 3
        results = self.collection.query(query_texts=[question], n_results=n_fetch)
        docs = results["documents"][0] # type: ignore
        metas = results["metadatas"][0] # type: ignore

        top_score = None
        if use_gate:
            # 2. Cross-encoder reranking
            scores = list(self.reranker.rerank(question, docs))
            ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)
            top_score = round(float(ranked[0][0]), 3)

            # 3. Hallucination refusal gate
            if top_score < SCORE_THRESHOLD:
                latency_ms = round((time.perf_counter() - start) * 1000, 1)
                return {
                    "answer": "Insufficient evidence in the indexed policy documents.",
                    "refused": True,
                    "top_score": top_score,
                    "citations": [],
                    "latency_ms": latency_ms,
                }

            top_chunks = ranked[:3]
        else:
            top_chunks = [(None, d, m) for d, m in zip(docs[:3], metas[:3])]

        # Build context + clean citation list
        context_parts = []
        citations = []
        for score, doc_text, meta in top_chunks:
            tag = f"{meta['source']} | Page {meta['page']}"
            context_parts.append(f"[{tag}]\n{doc_text}")
            citations.append({
                "source": meta["source"],
                "page": meta["page"],
                "score": round(float(score), 3) if score is not None else None,
            })

        answer = self._call_llm(question, "\n\n---\n\n".join(context_parts))
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        return {
            "answer": answer,
            "refused": "insufficient evidence" in answer.lower(),
            "top_score": top_score,
            "citations": citations,
            "latency_ms": latency_ms,
        }


if __name__ == "__main__":
    rag = PolicyRAG()

    test_questions = [
        "What is the penalty or obligation regarding children's personal data under the DPDP Act?",
        "What is the maximum penalty under Europe's GDPR or California's CCPA?",  # Out-of-scope trick question
    ]

    for q in test_questions:
        print(f"\nQ: {q}")
        res = rag.ask(q, use_gate=True)
        print(f"Refused: {res['refused']} | Top Rerank Score: {res['top_score']} | Latency: {res['latency_ms']} ms")
        print(f"Answer: {res['answer']}")
        print(f"Citations: {res['citations']}")