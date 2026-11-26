Demo video: TODO

# Help Center RAG Assistant

## Main Idea
**Help Center RAG Assistant** is a Retrieval-Augmented Generation (RAG) conversational assistant in Russian designed for a charitable and rehabilitation help center supporting children with disabilities and their families. Parents, guardians, volunteers, and specialists often need fast, accurate, and empathetic answers regarding rehabilitation programs, enrollment procedures, required medical/legal documents, schedules, assistive equipment lending, psychological support, and contacts. Instead of manually searching across scattered internal guides and FAQs, users can ask natural-language questions in Russian and receive grounded answers with explicit references to the center's knowledge base.

## Concepts
The project combines the following core AI and software engineering concepts:
- **Retrieval-Augmented Generation (RAG):** Grounding LLM responses in verified domain documents rather than relying on parametric model memory, reducing hallucinations on sensitive organizational rules, eligibility criteria, and procedures.
- **Metadata-Enriched Chunking:** Parsing structured Markdown documents with YAML frontmatter (title, category, target audience, last updated date, tags) and splitting content into semantically coherent sections/chunks while preserving document-level metadata in every vector payload.
- **Semantic Vector Search:** Encoding both knowledge base chunks and user queries into dense multilingual vector embeddings (`gemini-embedding-001`) stored in a local Qdrant vector database for cosine-similarity retrieval.
- **Grounded Generation & Guardrails:** Prompting the chat model (`gemini-3.5-flash-lite`) with retrieved context chunks, source citations, conversation history, and strict domain guardrails (refusing medical diagnoses, refusing unverified promises, and clearly stating when information is absent from the knowledge base).

## Design Details
The system is organized into two main pipelines:

1. **Offline Ingestion Pipeline:**
   - Reads synthetic Russian-language Markdown documents (`.md` with YAML frontmatter) and structured FAQ entries from the `data/` directory.
   - Extracts YAML metadata and splits documents by headings/paragraphs with controlled chunk size and overlap.
   - Generates embeddings via the Google Gemini Embeddings API (`gemini-embedding-001`).
   - Upserts vectors and structured metadata payloads (`source`, `title`, `category`, `section`, `text`) into a persistent local Qdrant collection (`qdrant_db/`).

2. **Online Query & Chat Pipeline:**
   - Accepts a user question in Russian through a Streamlit chat interface.
   - Embeds the user query with `gemini-embedding-001` and retrieves the top-$k$ most relevant chunks (with optional category filtering and similarity threshold).
   - Builds a grounded system + user prompt combining retrieved context, metadata citations, and recent chat turns.
   - Calls `gemini-3.5-flash-lite` via `google-genai` to generate a clear, supportive Russian response citing source documents, and displays expandable retrieved sources in the UI for transparency.

```
[Markdown Docs + YAML + FAQ]
             │
             ▼
   [Parser & Chunker]
             │
             ▼
[Gemini Embeddings (gemini-embedding-001)]
             │
             ▼
  [Local Qdrant Vector DB] ◄──── [User Query Embedding]
             │                             ▲
             ▼                             │
   [Top-K Context Chunks] ────────► [Streamlit Chat UI]
             │                             ▲
             ▼                             │
[Gemini Chat (gemini-3.5-flash-lite)] ─────┘
```

## Dataset Concept
To ensure privacy, zero PII exposure, and full reproducibility, the project uses a **curated synthetic dataset** in Russian representing realistic operational documentation of a children's disability help center:
- **Markdown Knowledge Base Documents with YAML Frontmatter:** Multi-section guides covering:
  - Enrollment rules, eligibility criteria, and required documents;
  - Rehabilitation and habilitation programs (physical therapy, speech therapy, ABA/behavioral support, sensory integration, occupational therapy);
  - Assistive equipment rental/lending service (wheelchairs, verticalizers, communication aids);
  - Legal, social, and psychological family support programs;
  - Visiting rules, safety policies, schedule, and accessibility infrastructure;
  - Volunteer onboarding and charitable aid applications.
- **Structured FAQ Collection:** Concise question-and-answer pairs addressing common parent inquiries (e.g., cost of services, waiting lists, missed session policies, sibling attendance, remote consultations).

Each document carries YAML metadata (`id`, `title`, `category`, `audience`, `updated_at`) to support traceable citations and metadata filtering.

## Technical Details
- **Language & Runtime:** Python 3.12 (`.venv` virtual environment)
- **LLM & Embeddings SDK:** `google-genai` (Google Gemini API)
  - **Chat Model:** `gemini-3.5-flash-lite`
  - **Embedding Model:** `gemini-embedding-001`
- **Vector Database:** `qdrant-client` running in local persistent mode (`qdrant_db/`, no external Docker container required)
- **User Interface:** Streamlit (`streamlit`) interactive chat web app with source inspection sidebar/expanders
- **Configuration & Parsing:** `python-dotenv` for `.env` secret/model configuration and `pyyaml` for Markdown YAML frontmatter parsing

## Requirements
- **System:** macOS / Linux / Windows with Python 3.12+ installed
- **API Access:** A valid Google Gemini API key (`GEMINI_API_KEY`) configured in `.env`
- **Python Dependencies:** Listed in `requirements.txt` (`google-genai`, `qdrant-client`, `streamlit`, `python-dotenv`, `pyyaml`)
- **Storage & Network:** ~200 MB free disk space for dependencies and local Qdrant index; outbound HTTPS access to Google Gemini API endpoints during indexing and chat inference

## Limitations
- **Synthetic Organizational Data:** All center names, addresses, phone numbers, schedules, and policies in the dataset are synthetic and created strictly for educational/demonstration purposes.
- **Not Medical or Legal Advice:** The assistant provides informational guidance strictly based on help center documentation; it cannot diagnose medical conditions, prescribe treatments, or replace certified medical/legal professionals.
- **Knowledge Cutoff & Retrieval Scope:** The assistant only answers from indexed documents in Qdrant; questions outside the dataset or requiring real-time CRM/schedule database integration (e.g., checking live appointment slots) are politely declined with contact instructions.
- **Local Single-Process Storage:** Qdrant in local file mode (`qdrant_db/`) locks the storage directory per process, so ingestion scripts and the Streamlit app should not write to the local DB concurrently, and horizontal multi-worker scaling requires switching Qdrant to server/cloud mode.
- **API Rate Limits:** Indexing and chat throughput are subject to Google Gemini API rate and quota limits on the configured API key.
