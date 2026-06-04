# Provider Contract Analyzer

A healthcare AI tool that extracts key terms from provider contracts and flags compliance issues — built on a custom RAG pipeline, not a black-box AI wrapper.

## The Problem

Provider contracts between insurance companies and healthcare providers are hundreds of pages long. Critical terms like timely filing limits, termination notice periods, and reimbursement rates are buried in dense legal language. When these terms are loaded incorrectly into internal systems, it leads to claim rejections, provider disputes, and compliance risk.

A single Tax ID can have multiple contract IDs, each with different timely filing limits. Without a fast way to query contract terms, analysts spend hours manually reading through documents — and mismatches still slip through.

## What This Tool Does

Upload any provider contract PDF and instantly extract:

- **Timely filing limit** — how many days the provider has to submit claims
- **Termination notice period** — how many days notice is required to exit the contract
- **Dispute resolution timeline** — how many days are allowed to resolve claim disputes
- **Effective and termination dates** — contract validity window
- **Reimbursement basis** — payment methodology (fee schedule, per diem, % of Medicare, etc.)

The tool also flags missing terms as compliance warnings and provides a conversational Q&A interface to ask any question about the contract.

## How It Works — The RAG Pipeline

This tool does not send the entire contract to Claude and ask it to figure everything out. That approach is slow, expensive, and hits context window limits on large documents. Instead, it uses a custom Retrieval Augmented Generation (RAG) pipeline:

**1. Text extraction**
The PDF is read page by page and all text is extracted.

**2. Chunking with overlap**
The full text is split into chunks of 1,000 characters with a 200 character overlap between consecutive chunks. The overlap ensures that meaning is not lost at chunk boundaries — a sentence split across two chunks will still be fully represented in at least one of them.

**3. Semantic embeddings**
Each chunk is converted into a 384-dimensional vector using the `all-MiniLM-L6-v2` sentence transformer model. These vectors represent the semantic meaning of each chunk — similar content ends up mathematically close in vector space.

**4. Similarity search**
When extracting a specific field (e.g. timely filing limit), a targeted query is embedded using the same model. The dot product between the query vector and all chunk vectors is computed, and the top 5 most semantically similar chunks are retrieved.

**5. Grounded extraction**
Only those top 5 chunks are sent to Claude with a strict instruction: extract the requested field from this context only, return a JSON object, and return null if the information is not present. Claude is not allowed to use its general training knowledge — it must ground its answer in the actual contract text.

**6. JSON parsing and display**
The structured output is parsed, displayed as metrics and a full JSON object, and missing fields are surfaced as compliance warnings.

This architecture means the tool works on contracts of any length, uses minimal API tokens per extraction, and never hallucinates values that are not in the document.

## Tech Stack

- **Python** — core language
- **Streamlit** — web interface
- **Anthropic Claude API** — language model for extraction and Q&A
- **sentence-transformers** — local embedding model (all-MiniLM-L6-v2)
- **pypdf** — PDF text extraction
- **NumPy** — vector similarity computation

## Running Locally

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your Anthropic API key:
   ```
   ANTHROPIC_API_KEY=your-key-here
   ```
4. Run the app:
   ```
   streamlit run contract_analyzer.py
   ```

## Future Roadmap

- **Phase 2 — Database comparison**: Connect to internal contract management tables and automatically flag discrepancies between what the contract states and what is loaded in the system
- **Phase 3 — Claims validation**: Pull actual claims data and compare paid amounts against contracted rates to identify overpayments and underpayments
- **Multi-contract analysis**: Load multiple contracts simultaneously and query across them — e.g. "which contract has the shortest timely filing limit?"

## Why This Matters

Contract compliance is a multi-billion dollar problem in healthcare. Manual contract loading errors cause incorrect claim payments, provider disputes, and regulatory risk. This tool reduces what is currently a hours-long manual review process to seconds, and catches mismatches before they become disputes.
