# Contributing

## Branching

- `main` — always working, always demoable
- `dev` — integration branch, merge here first
- Feature branches: `<module>/<short-description>`, e.g. `vision-core/bytetrack-integration`,
  `nlp-speech/whisper-malayalam-finetune`

## Module ownership

| Prefix | Owner | Module |
|---|---|---|
| `vision-core/*` | Member A | Detection, tracking, re-ID |
| `nlp-speech/*` | Member B | ASR, OCR, NL search |
| `backend/*` | Member C | Face recognition, API, DB, embeddings |
| `product-ux/*` | Member D | Dashboard, reports, compliance |

## Pull requests

1. Branch off `dev`.
2. Keep PRs scoped to one module where possible — cross-module PRs need both owners to review.
3. Include a one-line description of what changed and why in the PR body.
4. At least one other team member reviews before merging to `dev`.
5. Merge `dev` → `main` at the end of each roadmap phase (months 2, 4, 6, 8), after a
   full team demo/review.

## Commit messages

`<module>: short imperative description`

Examples:
- `vision-core: add ByteTrack integration for cross-frame tracking`
- `nlp-speech: fine-tune Whisper on Malayalam sample set`
- `backend: add FastAPI endpoint for case ingestion`
- `product-ux: draft chain-of-custody policy doc`

## Data handling

Never commit real case footage, identifiable faces/plates, or anything Cyberdome shares
under legal safeguards. Use `data/sample/` for public or synthetic data only. If in doubt, ask
before committing anything under `data/`.
