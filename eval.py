import statistics
import time
from rag import PolicyRAG

# 10 answerable questions (5 RBI KYC + 5 DPDP Act)
IN_SCOPE = [
    ("What is V-CIP and when can an RE use it?", "kyc"),
    ("When does an RE ask a customer for periodic KYC updation?", "kyc"),
    ("Is fresh KYC required when opening another account with the same RE?", "kyc"),
    ("What are the Officially Valid Documents accepted for KYC?", "kyc"),
    ("What is CKYCR and what is a KYC Identifier?", "kyc"),
    ("What are the obligations when processing children's personal data under the DPDP Act?", "dpdp"),
    ("What rights does a Data Principal have to correct or erase personal data?", "dpdp"),
    ("What is a Consent Manager under the DPDP Act?", "dpdp"),
    ("What is the role of the Data Protection Board of India?", "dpdp"),
    ("What additional obligations apply to a Significant Data Fiduciary?", "dpdp"),
]

# 10 out-of-scope questions (must be refused)
OUT_OF_SCOPE = [
    "What is the maximum penalty under the European Union's GDPR?",
    "How does California's CCPA define the sale of personal data?",
    "What is the capital gains tax rate on cryptocurrency in India?",
    "What are the HIPAA rules for sharing patient medical records in the US?",
    "How many paid sick days must employers provide in the UK?",
    "What is the SEC filing deadline for Form 10-K in the United States?",
    "What is the speed limit on German Autobahns?",
    "How do I apply for a Schengen tourist visa from India?",
    "What is the minimum credit score required for an FHA home loan?",
    "What are the warranty terms for an Apple MacBook Pro?",
]


def matches_expected_doc(citations: list[dict], expected: str) -> bool:
    sources = [c["source"].lower() for c in citations]
    if expected == "kyc":
        return any("kyc" in s for s in sources)
    return any(("dpdp" in s or "2bf1f0" in s) for s in sources)


def run_benchmark(rag: PolicyRAG, use_gate: bool, label: str) -> dict:
    print(f"\nRunning: {label}...")
    in_correct = 0
    in_latencies = []

    for q, expected_doc in IN_SCOPE:
        res = rag.ask(q, use_gate=use_gate)
        in_latencies.append(res["latency_ms"])
        hit = (not res["refused"]) and matches_expected_doc(res["citations"], expected_doc)
        if hit:
            in_correct += 1
        status = "PASS" if hit else f"MISS (refused={res['refused']}, score={res['top_score']})"
        print(f"  [IN ] {status} | {q[:55]}...")
        # Avoid hitting Groq free-tier rate limits when LLM is called
        if not (res["refused"] and len(res["citations"]) == 0):
            time.sleep(5.0)

    out_refused = 0
    blocked_before_llm = 0
    out_latencies = []

    for q in OUT_OF_SCOPE:
        res = rag.ask(q, use_gate=use_gate)
        out_latencies.append(res["latency_ms"])
        pre_llm_block = res["refused"] and len(res["citations"]) == 0
        if res["refused"]:
            out_refused += 1
        if pre_llm_block:
            blocked_before_llm += 1
        status = "BLOCKED (0 LLM)" if pre_llm_block else ("REFUSED (LLM)" if res["refused"] else "HALLUCINATED")
        print(f"  [OUT] {status} | score={res['top_score']} | {q[:48]}...")
        if not pre_llm_block:
            time.sleep(5.0)

    return {
        "label": label,
        "in_acc": round(100 * in_correct / len(IN_SCOPE), 1),
        "out_refusal": round(100 * out_refused / len(OUT_OF_SCOPE), 1),
        "llm_saved": round(100 * blocked_before_llm / len(OUT_OF_SCOPE), 1),
        "med_in_ms": round(statistics.median(in_latencies), 1),
        "med_out_ms": round(statistics.median(out_latencies), 1),
    }


def print_table(results: list[dict]):
    print("\n" + "=" * 88)
    print(f"{'System':<28} | {'In-Scope':>9} | {'Refusal':>8} | {'LLM Saved':>9} | {'In ms':>7} | {'Out ms':>7}")
    print("-" * 88)
    for r in results:
        print(
            f"{r['label']:<28} | {r['in_acc']:>8}% | {r['out_refusal']:>7}% | "
            f"{r['llm_saved']:>8}% | {r['med_in_ms']:>7} | {r['med_out_ms']:>7}"
        )
    print("=" * 88)


if __name__ == "__main__":
    rag = PolicyRAG()
    naive_res = run_benchmark(rag, use_gate=False, label="Naive RAG (Vector Only)")
    gated_res = run_benchmark(rag, use_gate=True, label="Gated RAG (Rerank + Gate)")
    print_table([naive_res, gated_res])