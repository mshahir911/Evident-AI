# AI-Powered Visual Investigation Platform

Turning thousands of hours of CCTV, mobile and social-media footage into searchable,
courtroom-ready evidence — built for Kerala Police's investigation workflows and languages.

Concept proposal prepared for discussion with Kerala Police Cyberdome.
Final-year B.Tech capstone project, AI & Data Science.

## Overview

This platform lets an investigator hold a conversation with case evidence instead of
manually scrubbing through CCTV, phone, and social-media footage:

- Multi-video, case-level ingestion (not one file at a time)
- Object, vehicle, and face detection across every uploaded clip
- Cross-camera person/vehicle re-identification
- Malayalam / English / Hindi / Tamil speech-to-text
- OCR for plates, signs, and documents
- Natural-language evidence search
- Auto-generated case timeline and draft report

See `docs/proposal/` for the full concept deck and `docs/papers/` for the literature
review backing each module.

## Repository structure

```
vision-core/       Detection, multi-camera tracking, re-identification
  detection/        Object & vehicle detection (YOLOv11 / RT-DETR / Grounding DINO)
  tracking/          Multi-camera tracking (ByteTrack)
  reid/              Person/vehicle re-identification (FastReID)
  notebooks/         Exploration & evaluation notebooks

nlp-speech/         Language understanding
  asr/               Multilingual speech-to-text (Whisper)
  ocr/               Plate & document OCR (PaddleOCR)
  nl-search/         Natural-language evidence search (FAISS, CLIP)

backend/            Services & storage
  api/               FastAPI application
  db/                PostgreSQL schema & migrations
  embeddings/        Vector store integration (Qdrant / FAISS)

product-ux/         Investigator-facing product
  dashboard/         Investigator query interface
  reports/           Auto timeline & report generation
  compliance/        Chain-of-custody & explainability design docs

docs/               Documentation
  proposal/          Concept proposal deck & related materials
  papers/            Literature review / IEEE reference papers
  roadmap/           Sprint plans, roadmap, meeting notes

data/               Local data (gitignored — never commit real case footage)
  raw/               Raw input videos (local only)
  sample/            Public/synthetic sample data for development

scripts/            One-off utility & setup scripts
tests/              Unit and integration tests
```

## Team & ownership

| Module | Owner | Focus |
|---|---|---|
| `vision-core/` | Member A | Detection, multi-camera tracking, re-identification |
| `nlp-speech/` | Member B | Malayalam/multilingual ASR, OCR, natural-language search |
| `backend/` | Member C | Face recognition pipeline, API, database, embeddings |
| `product-ux/` | Member D | Dashboard, auto-report generation, compliance, Cyberdome liaison |

See `CONTRIBUTING.md` for branch and PR conventions.

## Roadmap (8 months)

1. **Months 1–2 — Foundation:** research, dataset design, architecture, video ingestion & backend
2. **Months 3–4 — Perception:** object/vehicle detection, tracking, face recognition, OCR, speech
3. **Months 5–6 — Intelligence & UX:** natural-language search, timeline generation, investigator dashboard
4. **Months 7–8 — Hardening & Deployment:** testing at scale, optimization, evaluation, documentation

## Data & privacy

This repository never contains real case footage or identifiable evidence. `data/raw/`
is gitignored. Development and testing use public datasets or synthetic/self-recorded
footage until (and unless) Kerala Police Cyberdome grants access to anonymised sample
case data under appropriate legal safeguards.

## Getting started

```bash
git clone <this-repo-url>
cd ai-investigation-platform
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Each module folder has its own README with setup instructions once code lands there.
