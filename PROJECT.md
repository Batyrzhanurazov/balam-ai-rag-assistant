Demo video: https://youtu.be/h0AfDv07geg

# Help Center RAG Assistant — Public Foundation "Balam-ai"

## Main Idea
**Help Center RAG Assistant** is a multilingual (`RU` / `KK` / `EN`) Retrieval-Augmented Generation (RAG) conversational assistant built for the real **Public Foundation "Balam-ai" (`Общественный фонд «Балам-ай»`, https://balam-ai.kz/)**, a charitable organization operating a network of 6 rehabilitation centers for children and adults with disabilities in Astana, Kazakhstan since 2008. Because the foundation is a non-profit organization, staff members handle Call-center and WhatsApp inquiries alongside their primary duties, repeatedly answering routine organizational questions from parents. This project provides a grounded RAG engine (designed for seamless future WhatsApp integration) so parents, guardians, volunteers, donors, and partners receive instant, accurate answers about enrollment procedures, required documents (ЦОН, ИПР, Aleumet portal, medical card templates), the 8 state-standard special social services (ССУ), Tomatis therapy, adaptive school preparation, branch addresses by age group (under 18 and 18+), social projects, the "Sezim" volunteer club, and donation details — with explicit citations to official `balam-ai.kz` sections.

## Concepts
The project combines the following core AI and software engineering concepts:
- **Retrieval-Augmented Generation (RAG):** Grounding LLM responses in verified public documentation of the "Balam-ai" Foundation rather than relying on parametric model memory, eliminating hallucinations around addresses, phone numbers, legal licenses, bank requisites, and enrollment requirements.
- **Metadata-Enriched Section Chunking:** Parsing annotated Russian Markdown documents with YAML frontmatter (`id`, `title`, `category`, `language`, `source`, `last_updated`) and splitting them along semantic `##` headings so each chunk represents a self-contained service, project, branch group, or policy while retaining full document metadata.
- **Semantic Vector Search:** Encoding knowledge base chunks and user queries into dense multilingual vector embeddings (`gemini-embedding-001`) indexed in a persistent local Qdrant vector database (`qdrant_db/`) for cosine-similarity retrieval and optional category filtering.
- **Grounded Generation & Domain Guardrails:** Prompting `gemini-3.5-flash-lite` with retrieved context, source URLs (`https://balam-ai.kz/...`), and strict guardrails (no medical diagnoses or treatment prescriptions, no fabricated facts, and transparent fallback to official Call-center contacts when a question falls outside the knowledge base).

## Design Details
The system is organized into two main pipelines:

1. **Offline Ingestion Pipeline:**
   - Reads the 13 curated Russian-language Markdown files from `data/raw/`.
   - Parses YAML frontmatter (`pyyaml`) and splits content by `##` sections (with controlled size/overlap fallback for long sections).
   - Generates dense embeddings via the Google Gemini Embeddings API (`gemini-embedding-001`).
   - Upserts vectors and structured metadata payloads (`id`, `title`, `category`, `source`, `section`, `last_updated`, `text`) into a local Qdrant collection (`qdrant_db/`).

2. **Online Query & Chat Pipeline:**
   - Accepts natural-language questions in Russian via a Streamlit chat interface.
   - Embeds the user query with `gemini-embedding-001` and retrieves the top-$k$ most relevant chunks from Qdrant.
   - Constructs a grounded prompt combining retrieved chunks, `balam-ai.kz` source links, and recent chat history.
   - Calls `gemini-3.5-flash-lite` via `google-genai` to produce an accurate Russian response and renders expandable source cards in the UI.

```
[balam-ai.kz Annotated Markdown Docs (data/raw/*.md)]
                         │
                         ▼
          [YAML Frontmatter & ## Section Chunker]
                         │
                         ▼
        [Gemini Embeddings (gemini-embedding-001)]
                         │
                         ▼
          [Local Qdrant Vector DB] ◄──── [User Query Embedding]
                         │                         ▲
                         ▼                         │
             [Top-K Context Chunks] ────► [Streamlit Chat UI]
                         │                         ▲
                         ▼                         │
        [Gemini Chat (gemini-3.5-flash-lite)] ─────┘
```

## Dataset Concept
The knowledge base in `data/raw/` is an **annotated real-world Russian dataset** extracted strictly from the public frontend content of **https://balam-ai.kz/** (excluding any backend configs, secrets, or personal user data). Every file is cleaned of HTML/Vue markup and template variables, structured with `##` headings for clean RAG chunking, and annotated with YAML frontmatter (`id`, `title`, `category`, `language: ru`, `source`, `last_updated`).

The dataset consists of **13 thematic Markdown documents** across 9 categories:
1. `01_about_and_team.md` (`about`) — Foundation mission (since 2008, 1,200+ children helped, 6 centers, 40+ specialists), leadership & center directors, state licenses, regulatory laws, family reviews, and open vacancies.
2. `02_enrollment_and_documents.md` (`about`) — Step-by-step admission requirements (8 required documents including ЦОН application, ИПР extract, Astana registration, Aleumet portal), downloadable medical card links, and age-based branch routing.
3. `03_equipment_and_safety.md` (`about`) — Rehabilitation equipment across centers ("Dom Sovy" sensory hall, "Sovolet PRO 2.0", sensory rooms, TalksUp, interactive sandbox/floor/climbing wall, Logomirror, exercise machines) and sanitary/security systems (UV recirculators, Protector AI video analytics, access control).
4. `04_services_ssu.md` (`services`) — Detailed breakdown of all 8 state-standard special social services (ССУ): socio-domestic, socio-medical, socio-pedagogical, socio-psychological, socio-labor, socio-cultural, socio-legal, and socio-economic.
5. `05_services_rehab_and_education.md` (`services`) — Tomatis neurosensory therapy (from 6 months, 4 impact zones), "Adaptive School Preparation" project for children with ASD, social adaptation (hippotherapy, mini-farm, quail breeding), and methodological guide.
6. `06_projects.md` (`projects`) — Impact overview (employment for parents, crisis center at Zhankent 100, 2024 Best Project on sign language) and all 10 implemented social/charitable projects ("Social House", "Merry Farmer", "Atameken Green Technologies", "Atameken Inclusive Cafe", "Ashyq Alem" ABA therapy, "Ana men Bala", "Create a Miracle", "My Landmark", "Bar Zhaqsylyq — Balalargha", "Sezim").
7. `07_centers_and_contacts.md` (`contacts`) — Addresses of all 6 Astana branches (4 for under-18, 2 for 18+), Call-center phones, WhatsApp, email, working hours (Mon–Fri 08:00–18:00), БИН, VAT certificate, and Kaspi/Forte bank accounts.
8. `08_reports_and_results.md` (`reports`) — Annual PDF report links (2024, 2025) and key quantitative impact metrics of the foundation.
9. `09_events_and_festivals.md` (`events`) — Annual "Sezim" charity ball (since 2022), QAZAQ SIGN FEST 2025 (including deaf community statistics and state ТСР support in Kazakhstan), outdoor family trips, and cultural events.
10. `10_news.md` (`events`) — Public 2026 news items (staff communication training, inclusive Nauryz celebration, Musical Theater of Young Spectators visit, World Autism Awareness Day, KazMunayGas charity fair).
11. `11_volunteers_sezim.md` (`volunteers`) — "Sezim" volunteer club overview, WhatsApp onboarding contact, and 4 volunteering tracks (events, child accompaniment, media, pro bono education).
12. `12_donate.md` (`donate`) — Transparency principles (100% directed to children's programs), Kaspi Pay link/QR instructions, and official Kaspi Bank / ForteBank transfer details.
13. `13_partners.md` (`partners`) — Full list of 46 partner organizations across 4 groups: government bodies (10), corporations (9), foundations/NGOs/institutions (13), and SMEs (14).

## Technical Details
- **Language & Runtime:** Python 3.12 (`.venv` virtual environment)
- **LLM & Embeddings SDK:** `google-genai` (Google Gemini API)
  - **Chat Model:** `gemini-3.5-flash-lite`
  - **Embedding Model:** `gemini-embedding-001` (3072-dim cosine vectors)
- **Vector Database:** `qdrant-client` in persistent local storage mode (`qdrant_db/`, collection `balam_ai_docs`, deterministic `uuid5` point IDs, optional metadata category filtering, and automatic read-only snapshot support when Streamlit holds the primary lock)
- **RAG Pipeline & Thresholding:** `RAGPipeline` (`src/rag.py`) with tuned similarity gate `min_score = 0.58` (filtering out off-topic queries before calling the LLM), XML `<chunk>` grounding, inline `[1]`, `[2]` citations, and multi-turn conversation history
- **User Interface:** Streamlit (`src/app.py`) interactive chat web application with sidebar controls (`top_k`, `min_score`, category filter, 6 quick-test buttons) and expandable Qdrant source cards
- **Evaluation & Testing:**
  - `eval/evaluate.py` — 12-case multilingual benchmark (8 Russian + 1 Kazakh + 1 English in-domain queries + 2 out-of-domain fallback queries): **100.0% Retrieval Hit Rate@4**, **1.000 MRR**, **100.0% Citation Rate**, and **100.0% Fallback Accuracy**
  - `tests/test_unit.py` — offline `unittest` suite covering YAML/Markdown chunking, local Qdrant deduplication/filtering, and RAG fallback logic
- **Configuration & Parsing:** `python-dotenv` for `.env` management and `pyyaml` for YAML frontmatter extraction

## Requirements
- **System:** macOS / Linux / Windows with Python 3.12+ installed
- **API Access:** A valid Google Gemini API key (`GEMINI_API_KEY`) configured in `.env`
- **Python Dependencies:** Installed from `requirements.txt` (`google-genai`, `qdrant-client`, `streamlit`, `python-dotenv`, `pyyaml`)
- **Storage & Network:** ~200 MB free disk space for `.venv` and local `qdrant_db/`; internet connection for Google Gemini API calls

## Limitations
- **Snapshot of Public Website Content:** The assistant answers strictly from the static snapshot of `balam-ai.kz` Markdown documents indexed in Qdrant (`last_updated: 2026-11-26`); it has no live connection to internal CRM systems, real-time seat availability in branches, or external legal databases.
- **Not Medical or Legal Advice:** Responses provide informational guidance based on foundation materials and cannot substitute certified medical diagnoses, ПМПК/МСЭ commissions, or formal legal representation.
- **Multilingual Query Understanding (RU / KK / EN):** Although the knowledge base documents are stored in Russian (`language: ru`), `RAGPipeline` automatically detects Kazakh (both literary and colloquial Cyrillic transliteration) and English queries, translates them into Russian for high-recall Qdrant vector search, and generates grounded responses in the user's original language.
- **Local Single-Process Vector Store:** Local file-based Qdrant (`qdrant_db/`) uses a file lock per process, so ingestion and the Streamlit app should not write concurrently; multi-worker deployment requires a Qdrant server/cloud instance.
- **API Quotas:** Embedding generation and chat responses depend on Google Gemini API availability and rate limits.
