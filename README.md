# Automated Resume Triage & Candidate Routing (Project 1)

An end-to-end LLM workflow built with **LangChain LCEL**, **Google Gemini (`gemini-2.5-flash`)**, **Gradio**, **Upstash Redis**, **Langfuse**, and **Input/Output Guardrails** for automated candidate screening and HR routing.

## Problem Statement & Objectives
Recruiting teams spend significant time manually reading resumes, checking role fit, flagging suspicious submissions, and drafting personalized candidate emails. This system automates resume triage by:
- Extracting candidate details and skills in parallel
- Scoring role fit against a target role and job description
- Routing candidates into **SHORTLIST**, **HOLD**, **REJECT**, or **INVALID** queues
- Generating structured Pydantic triage tickets and context-aware email drafts

## Workflow & Architecture
1. **Input Guardrails:** Validates minimum/maximum input length, required fields, and blocks prompt-injection patterns before invoking the LLM.
2. **Redis Cache Lookup:** Hashes `(target_role + job_description + resume_text)` to return instant cached responses for duplicate submissions.
3. **LCEL Parallel Analysis (`RunnableParallel`):** Concurrently runs name extraction, skill extraction, role-fit scoring, and risk/validity checks.
4. **Conditional Routing (`RunnableBranch`):** Routes candidates to tailored email/notice generators based on decision and safety flags.
5. **Output Guardrails & Structured Ticket:** Clamps fit scores (`0–100`), flags risky offer/PII terms for human review, and outputs a validated `CandidateTriageTicket`.
6. **Observability & Evaluation:** Logs execution traces, latency, and token usage in **Langfuse**, with automated scenario verification in `evaluate.py`.

## Tech Stack
- **LLM & Orchestration:** Google Gemini (`gemini-2.5-flash`), LangChain Core (LCEL), Pydantic
- **Frontend & Deployment:** Gradio (`app.py`), Hugging Face Spaces
- **Caching & Observability:** Upstash Redis (`redis-py`), Langfuse
- **Evaluation:** Custom test suite (`evaluate.py`)

## Setup & Installation
1. Clone the repository:
   ```bash
   git clone [https://github.com/habeebunnisa921-create/resume-extractor.git](https://github.com/habeebunnisa921-create/resume-extractor.git)
   cd resume-extractor

