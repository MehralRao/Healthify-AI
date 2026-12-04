# Healthify AI

**An AI-powered health and nutrition information studio | V2.2**

A full-stack educational AI application combining retrieval-augmented generation (RAG), semantic search, natural language processing and live nutrition data in a custom Flask web interface.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?logo=flask) ![RAG](https://img.shields.io/badge/RAG-Hybrid%20Retrieval-087b65) ![LLM](https://img.shields.io/badge/LLM-GPT--OSS%2020B-087b65)

> Research and portfolio prototype. Not a diagnostic system, medical professional or emergency service. Use fictional examples only.

## Overview

Healthify AI began as a collaborative academic project. V2.2 is an individual extension that replaces the earlier classification-focused approach with a source-grounded conversational assistant. It connects an LLM to a medical knowledge base and USDA nutrition data, with a dedicated interface for inspecting retrieved sources and extracted symptoms.

## Key features

- **Medical RAG:** hybrid semantic and keyword retrieval from MedlinePlus.
- **Intent routing:** GPT-OSS 20B via Groq interprets health, nutrition, mixed and follow-up questions.
- **NLP:** spaCy phrase matching with symptom, negation and duration extraction.
- **Nutrition explorer:** ranked USDA food matches, nutrient values per 100 g, caching and rate-limit handling.
- **General meal ideas:** educational balanced-meal examples without unnecessary per-ingredient API calls.
- **Experimental safety layer:** rule-based emergency warning detection before standard processing.
- **Custom interface:** Markdown tables, citations, analysis sidebar, optional browser-local chat history, rename/delete controls and light/dark mode.

## System architecture

```mermaid
flowchart TD
    A[HTML CSS JavaScript interface] --> B[Flask API]
    B --> C[Safety screening and spaCy NLP]
    C -->|Warning matched| D[Urgent care guidance]
    C -->|Otherwise| E[LLM intent routing]
    E --> F[Hybrid medical retrieval]
    E --> G[USDA ranked food search and cache]
    F --> H[MiniLM and FAISS]
    H --> I[Grounded response generation]
    G --> I
    I --> J[Markdown answer and source references]
```

## Technology stack

| Layer | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript, Marked, DOMPurify |
| Backend | Python, Flask |
| Language model | GPT-OSS 20B, Groq API |
| Embeddings | all-MiniLM-L6-v2, Sentence Transformers |
| Retrieval | FAISS, cosine similarity, title-keyword matching |
| NLP | spaCy, PhraseMatcher, regular expressions |
| Knowledge sources | MedlinePlus, USDA FoodData Central |

## Retrieval pipeline

The notebook snapshot contains **1,015 health topics and 3,428 chunks**. Text was split into 180-token windows with 40-token overlap and embedded into normalized 384-dimensional vectors. FAISS retrieves candidate chunks; a weighted semantic and title-keyword score reranks them. Results are grouped by source URL, with up to five distinct references supplied to the response generator.

## Evaluation

The following results are from small, manually authored notebook development tests. They are not diagnostic accuracy or evidence of clinical safety.

| Metric | Initial | Improved development set |
| --- | ---: | ---: |
| Symptom extraction (10 examples) | 90% | 100% |
| Safety accuracy (17 examples) | 70.59% | 100% |
| Safety precision | 77.78% | 100% |
| Safety recall | 70% | 100% |
| Safety F1 | 73.68% | 100% |

Initial retrieval Hit@5 and Recall@5 were 100% on 12 authored questions; initial tool selection was correct on 7/7 examples. The improved rules were tuned on the original cases. A separate set of 12 additional safety examples yielded 91.67% accuracy and 85.71% recall before subsequent web-app changes. The final application has not been independently reevaluated on a representative clinical dataset.

The notebook development scores are also available in [evaluation results](results/performance_comparison.csv).

## Local setup

Python 3.11 is recommended for deployment; the application was also manually tested on Windows with Python 3.14.

```bash
git clone https://github.com/MehralRao/Healthify-AI.git
cd Healthify-AI
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
Copy-Item .env.example .env
```

Set your own API keys in the local `.env` file:

```dotenv
GROQ_API_KEY=your_groq_api_key
USDA_API_KEY=DEMO_KEY
```

A registered free USDA key is preferable for higher request limits. Never commit real keys or private health information.

If `knowledge_base/medical_index.faiss` is not already present, build it once from the included ordered chunks using the original embedding and indexing approach:

```bash
python build_index.py
```

Then start the application:

```bash
python app.py
```

Open http://127.0.0.1:5000. The embedding model may download during the first launch.

## Example questions

- What is anemia?
- What is the difference between type 1 and type 2 diabetes?
- What nutrients are present in raw papaya?
- Compare apples and bananas per 100 grams.
- Suggest a balanced lunch.

## Project status

Healthify AI V2.2 is a locally tested, standalone Flask research prototype. Cloud deployment is not yet available. The included index-building utility supports reproducible local setup.

## Limitations and privacy

- Retrieval and LLM responses may be incomplete, incorrect or poorly grounded.
- Symptom extraction and emergency screening are experimental and may miss urgent symptoms or produce false alerts.
- Nutrition values depend on the selected food entry and API availability.
- Messages may be sent to Groq and food queries to USDA. Optional saved conversations reside in browser storage until deleted; they are not encrypted medical records.
- The application does not provide diagnosis, prescriptions, personalized treatment or emergency triage.

## Data sources and credits

- [MedlinePlus health topics XML](https://medlineplus.gov/xml.html), US National Library of Medicine. See [content-use guidance](https://medlineplus.gov/about/using/usingcontent/).
- [USDA FoodData Central](https://fdc.nal.usda.gov/).
- [MiniLM sentence embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

V2.2 is an individual portfolio extension by **Mehral Arif Rao** of an earlier collaborative Healthify academic project. The original work was a team effort. Third-party data, libraries and models retain their respective terms. This project is independent and is not endorsed by its data providers.

[GitHub profile](https://github.com/MehralRao)
