# CareerForge AI — AI-Powered Career Workspace

CareerForge AI is a Streamlit-based career assistance application that combines resume analysis, resume-grounded question answering, job-description analysis, resume–job matching, interview preparation, adaptive mock interviews, and AI career coaching in one workspace.

The project uses existing language models through the Groq API. It is an AI application built around LLMs, retrieval, Python business logic, and workflow orchestration; it is **not** a newly trained foundation model.

## Features

### 1. Resume Analysis
- Upload a text-based PDF resume.
- Extract resume text using `pypdf`.
- Generate structured feedback including skills, strengths, weaknesses, projects, experience, and improvement suggestions.
- Calculate a 100-point resume score using the project's defined scoring categories.

### 2. Resume Q&A with RAG
- Ask natural-language questions about the uploaded resume.
- Split resume content into section-aware chunks, including separate project chunks where possible.
- Generate normalized embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Search relevant chunks with FAISS (`IndexFlatIP`) and section-aware ranking.
- Pass retrieved resume evidence to the Groq-powered answer generator.

### 3. Job Description Analysis
- Analyze pasted job descriptions.
- Extract role, company, required/preferred skills, responsibilities, qualifications, experience requirements, and ATS keywords.

### 4. Resume–Job Matching
- Compare resume skills with job requirements using deterministic Python matching and skill aliases.
- Calculate a weighted match score: 80% required-skill coverage and 20% preferred-skill coverage.
- Use the LLM for qualitative explanation and project relevance.
- The score is a textual skill-coverage heuristic, not a hiring probability or a measurement of real-world competence.

### 5. Interview Preparation
- Generate technical, project, HR/behavioral, and skill-gap questions.
- Run an adaptive mock interview using a LangGraph workflow.
- Select interview track, grounding source, and difficulty.
- Review answer evaluations and a final interview report.

### 6. AI Career Coach
- Combine available resume, job-match, and interview information.
- Produce career-readiness feedback, skill gaps, a learning roadmap, project recommendations, target roles, and interview guidance.

### 7. Token-Efficient Conversation Memory
The Resume Q&A module includes a hybrid conversation-memory approach:
- Keeps the latest three exchanges for immediate continuity.
- Builds a compact extractive summary of older exchanges locally, without an additional LLM summarization request.
- Embeds archived exchanges using the existing sentence-transformer model and indexes them in an in-memory FAISS index.
- Retrieves up to two relevant older exchanges for a new question.
- Applies a character-budget guard to reduce prompt size.
- Keeps the uploaded resume as the source of truth for candidate-specific facts; conversation memory is used for continuity and reference resolution.

Conversation memory is session-scoped and in-memory. It is not a persistent cross-session memory store. The prompt budget uses a character-based token estimate, not an exact model tokenizer count.

## Technology Stack

- **Frontend/UI:** Streamlit
- **Language:** Python
- **LLM API:** Groq
- **Configured chat models:** `openai/gpt-oss-20b` (default), `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`
- **Embeddings:** Sentence Transformers — `all-MiniLM-L6-v2`
- **Vector search:** FAISS (`IndexFlatIP`)
- **RAG:** Custom PDF parsing, section-aware chunking, embedding, retrieval, and context construction
- **Agent/workflow orchestration:** LangGraph
- **PDF parsing:** pypdf
- **Configuration:** python-dotenv

## Project Structure

```text
CareerForge-AI/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
└── utils/
    ├── __init__.py
    ├── ai_analyzer.py
    ├── career_coach.py
    ├── career_coach_validator.py
    ├── chunker.py
    ├── conversation_memory.py
    ├── embeddings.py
    ├── groq_qa_analyzer.py
    ├── interview_prep.py
    ├── jd_analyzer.py
    ├── langchain_interview.py
    ├── langgraph_interview.py
    ├── llm_config.py
    ├── matcher.py
    ├── pdf_parser.py
    ├── prompts.py
    ├── retriever.py
    ├── validators.py
    ├── security.py
    └── vector_store.py
```

## Prerequisites

- Python 3.10 or newer (Python 3.10/3.11 is a sensible starting point for compatibility with the ML dependencies).
- A Groq API key.
- Internet access on first run so the embedding model can be downloaded by Sentence Transformers if it is not already cached.

An optional Hugging Face token (`HF_TOKEN`) can be supplied if needed to access the embedding model in your environment. `GROQ_API_KEY` is required to use Groq-powered AI features, but it is checked lazily so the Streamlit interface can start and display a configuration warning when the key is missing.

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/CareerForge-AI.git
cd CareerForge-AI
```

Replace `YOUR-USERNAME` with your GitHub username and use your actual repository name if different.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Note: `faiss-cpu`, PyTorch, and Sentence Transformers are platform-dependent and can take time to install. If installation fails, check your Python version and the package's supported platform wheels.

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your own Groq API key.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=
APP_ACCESS_PASSWORD=
```

Never commit `.env` or paste your API key into source code. The `.gitignore` file excludes it.

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) in the terminal.

Optional static security scans:

```bash
bandit -r app.py utils
pip-audit -r requirements.txt
```

These checks do not replace a live end-to-end test with a valid Groq API key or a deployment-specific penetration/load test.

## How the Resume Q&A RAG Flow Works

1. The user uploads a PDF resume.
2. `utils/pdf_parser.py` extracts text from the PDF.
3. `utils/chunker.py` splits the text into meaningful sections and chunks.
4. `utils/embeddings.py` creates normalized embeddings with `all-MiniLM-L6-v2`.
5. `utils/vector_store.py` builds a FAISS similarity index.
6. `utils/retriever.py` retrieves relevant chunks and applies section-aware ranking.
7. `utils/groq_qa_analyzer.py` combines retrieved resume context, the question, and selected conversation memory into a prompt for the Groq model.
8. The LLM generates a response grounded in the supplied context.

## Important Notes and Limitations

- PDF text extraction is designed for text-based PDFs; scanned image-only PDFs may require OCR, which is not currently included.
- LLM-generated analysis can contain errors. Review important career decisions and verify extracted details against the original resume.
- Resume and retrieved context are sent to the configured Groq API for inference. Do not upload documents unless you are comfortable with that processing.
- Resume matching is a heuristic based on textual skill coverage and should not be interpreted as a hiring prediction.
- Conversation-memory FAISS indexing is in-memory and scoped to the active Streamlit session. It is cleared when the conversation is cleared or a different resume is loaded.
- The prompt token estimate is approximate; actual tokenization depends on the selected model.
- Model availability and API limits depend on the Groq account and current provider offering.

## Security and Deployment Hardening

- The selected Groq model is stored in a `ContextVar`, so concurrent Streamlit script threads do not overwrite a process-global active model.
- Groq SDK and LangChain clients are created lazily. A missing API key no longer prevents the UI from starting; AI actions display a configuration error.
- Groq clients use a 30-second timeout and bounded SDK retries for supported transient failures.
- Provider usage telemetry is process-wide by model and protected by a lock. It is operational telemetry, not per-user billing or private user history.
- Resume uploads are limited to 5 MB, 25 pages and 100,000 extracted characters. The parser checks PDF signatures, rejects encrypted PDFs and returns safe validation errors.
- Resume identity uses SHA-256 of the uploaded bytes rather than filename and size.
- Embedding model loading is lazy and reused within a Python process to reduce startup cost.
- User-provided resumes, job descriptions and interview history are explicitly marked as untrusted data in model instructions. This is a mitigation, not a guarantee against prompt injection.
- An optional shared-password barrier can be enabled with `APP_ACCESS_PASSWORD`. This is suitable only for a small private demo; it is not a per-user account system, SSO, or full authorization layer.
- Streamlit config enables XSRF protection, CORS and a 5 MB upload cap. Keep the app behind a trusted HTTPS reverse proxy or managed hosting ingress when exposing it remotely.
- No public deployment should be considered production-ready until individual authentication, authorization, per-user persistent storage, rate limiting, retention/deletion controls, dependency scanning and load testing are configured for that deployment.
- Keep API keys in `.env` or a secure deployment secret manager.
- Do not commit `.env`, credentials, uploaded resumes, private datasets, virtual environments, or local caches.
- If an API key is accidentally pushed to GitHub, revoke/rotate it immediately. Removing it in a later commit does not make the exposed key safe.

## Future Improvements

- OCR support for scanned resumes.
- Persistent, user-isolated conversation memory with explicit retention and deletion controls.
- Exact tokenizer-based prompt budgeting for each supported model.
- Automated integration tests with mocked LLM responses.
- Deployment configuration and observability for production use.

## Author

**Somya Menariya**  

