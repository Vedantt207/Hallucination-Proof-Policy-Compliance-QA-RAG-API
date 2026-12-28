# Hallucination-Proof Policy & Compliance QA

A local retrieval-augmented generation (RAG) application for answering questions from two policy documents:

- RBI KYC FAQs
- Digital Personal Data Protection (DPDP) Act, 2023

The system retrieves relevant PDF chunks with ChromaDB, reranks them with a cross-encoder, and rejects out-of-scope questions before invoking the Groq LLM. Responses include source filenames and PDF page numbers.

## Why This Project

Naive vector search can retrieve loosely related text and pass it to an LLM. This project adds a cross-encoder relevance gate so unrelated questions are refused instead of answered from weak or absent evidence.

## Architecture

```text
PDF documents
    |
    v
PyMuPDF extraction + overlapping text chunks
    |
    v
ChromaDB persistent vector collection
    |
    v
Vector retrieval (10 candidates for gated mode, 3 for naive mode)
    |
    v
Cross-encoder reranking
    |
    +-- Relevance score < 0.0 --> refuse immediately (no LLM call)
    |
    +-- Relevant evidence --> send top 3 chunks to Groq
                                  |
                                  v
                         Answer + inline citations
```

## Project Files

| File | Purpose |
|---|---|
| `ingest.py` | Extracts PDF text, creates overlapping chunks, and indexes them in ChromaDB |
| `rag.py` | Retrieves and reranks chunks, applies the relevance gate, and calls the Groq API |
| `api.py` | Exposes the QA system through a FastAPI service |
| `eval.py` | Benchmarks naive vector RAG against gated reranking RAG |
| `docs/` | Source policy PDFs |
| `chroma_db/` | Persisted ChromaDB index |

## Requirements

- Windows with Python 3.11
- Groq API key
- Internet access for the Groq API
- The included `venv/` environment or a separately provisioned Python environment

Python dependencies are listed in `requirements.txt`:

- `chromadb`
- `fastembed`
- `pymupdf`
- `fastapi`
- `uvicorn`
- `httpx`
- `python-dotenv`

## Setup

From the project directory:

```powershell
.\venv\Scripts\Activate.ps1
```
Create `.env` in the project directory:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Index the policy PDFs:

```powershell
python ingest.py
```

## Run the API

```powershell
uvicorn api:app --reload
```

Open:

- API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Example Request

```powershell
$body = @{
    question = "What is V-CIP and when can an RE use it?"
    use_gate = $true
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Example output shape:

```json
{
  "answer": "The answer grounded in the indexed policy documents.",
  "refused": false,
  "top_score": 2.5,
  "citations": [
    {
      "source": "RBI_KYC_FAQs.pdf",
      "page": 12,
      "score": 2.5
    }
  ],
  "latency_ms": 1285.8
}
```

## Benchmark

Run the evaluation suite:

```powershell
python eval.py
```

The benchmark contains:

- 10 in-scope questions: 5 from RBI KYC and 5 from the DPDP Act
- 10 deliberately out-of-scope questions covering unrelated laws and topics

Each system is scored on in-scope answer accuracy, out-of-scope refusal rate, and median latency.

### Terminal Results

Measured results from the project benchmark:

| System | In-Scope Accuracy | Out-of-Scope Refusal | LLM Calls Saved | Median In-Scope Latency | Median Out-of-Scope Latency |
|---|---:|---:|---:|---:|---:|
| Naive RAG (Vector Only) | 80.0% | 100.0% | 0.0% | 1238.2 ms | 895.0 ms |
| Gated RAG (Rerank + Gate) | 80.0% | 100.0% | 100.0% | 1285.8 ms | 483.6 ms |

Key findings:

- Both configurations answered 8 of 10 in-scope questions correctly.
- Both refused all 10 out-of-scope questions.
- The gated system blocked all out-of-scope questions before calling the LLM.
- Gated out-of-scope requests were faster by median latency because they did not wait for an LLM response.
- The naive system still refused many unrelated questions, but only after the LLM processed them.

## Known Evaluation Limitations

- The benchmark uses a fixed threshold of `0.0` and a single reranker model.
- In-scope misses occurred for an OVD question and a Significant Data Fiduciary obligations question.
- Refusal quality is measured across 10 fixed examples, not a full policy corpus test suite.
- Groq rate limits can affect latency and retry behavior.
- Results can change as source PDFs or the reranker model change.

## Safety and Scope

This is a document-grounded QA prototype, not legal advice. Answers are generated only from the indexed PDFs, and the system should refuse questions outside the indexed material.
