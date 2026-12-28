# Hallucination-Proof Policy & Compliance QA

A local retrieval-augmented generation (RAG) application for answering questions from two policy documents:

- RBI KYC FAQs
- Digital Personal Data Protection (DPDP) Act, 2023

The system retrieves relevant PDF chunks with ChromaDB, reranks them with a cross-encoder, and rejects out-of-scope questions before invoking the Groq LLM. Responses include source filenames and PDF page numbers.

## Why This Project

Naive vector search can retrieve loosely related text and pass it to an LLM. This project adds a cross-encoder relevance gate so unrelated questions are refused before any LLM call. In the benchmark below, this saves calls and off-topic latency; the refusal rate matches the naive baseline.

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
Cross-encoder reranking (gated mode only)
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
| `chroma_db/` | ChromaDB index, created locally by `ingest.py` |

## Requirements

- Windows with Python 3.11
- Groq API key
- Internet access for the Groq API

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
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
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

Each system is scored on in-scope pass rate (not refused, and at least one citation from the expected PDF; answer text is not checked), out-of-scope refusal rate, and median latency.

### Results

| System | In-Scope Pass Rate | Out-of-Scope Refusal | LLM Calls Saved (Out-of-Scope) | Median In-Scope Latency | Median Out-of-Scope Latency |
|---|---:|---:|---:|---:|---:|
| Naive RAG (Vector Only) | 80.0% | 100.0% | 0.0% | 1063.5 ms | 779.7 ms |
| Gated RAG (Rerank + Gate) | 80.0% | 100.0% | 100.0% | 1181.6 ms | 369.3 ms |

Key findings:

- Both configurations passed 8 of 10 in-scope questions and refused all 10 out-of-scope questions.
- The gate blocked all 10 out-of-scope questions before the LLM call, cutting their median latency by 52.6%.
- Median in-scope latency was about 11% higher with reranking.

## Known Evaluation Limitations

- The in-scope score does not verify that answers are correct.
- The threshold is fixed at `0.0` and was tested with a single reranker model.
- The test set is 20 questions, and the out-of-scope ones are clearly unrelated to the documents.
- Latency depends on the network and Groq rate limits.

## Safety and Scope

This is a document-grounded QA prototype, not legal advice. The LLM is instructed to answer only from the indexed PDFs, and the system should refuse questions outside the indexed material.
