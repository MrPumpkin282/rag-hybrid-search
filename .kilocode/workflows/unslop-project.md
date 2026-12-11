# Token-Safe Unslop, Deslop & Verify Workflow (200k Budget)

## Hard Token & LLM Guardrails
- NEVER read files under `data/` except `data/eval/chunking_benchmark_report.json`.
- NEVER run `src/eval/benchmark.py` or live LLM loops during verification.
- Make targeted search/replace edits; do NOT rewrite entire files unnecessarily.
- Verify strictly by running `python scripts/verify_local.py` (0 API tokens).
- Max 2 fix retries per phase. If checks still fail after 2 retries, stop and print the short traceback.

## Phase 1: Deslop Docs (Run in its own fresh Kilo Code task)
Use the `deslop` skill on `README.md`, `DOCS.md`, and `DEMO_WALKTHROUGH.md`.
- Cut total root Markdown below 22 KB; merge useful setup/API/benchmark facts into `README.md` and remove redundant filler.
- Pull exact benchmark figures from `data/eval/chunking_benchmark_report.json`.
- Verify with `python scripts/verify_local.py`.

## Phase 2: Deslop Code & Cap LLM Calls (Run in a fresh Kilo Code task)
Use the `deslop` skill on `src/` and `scripts/index_pdf.py`.
- Strip narrating comments, redundant docstrings on private helpers, and dead fallback code.
- In `src/generation/verifier.py`: ensure all claims for an answer are verified in ONE batched LLM call (never 1 call per claim) and enforce a strict `max_tokens` cap.
- In `src/ingestion/chunker.py`: add a min-chunk-size merge threshold for semantic chunking so single sentences aren't embedded individually.
- In `tests/`: add minimal `pytest` unit tests for `chunker.py`, `hybrid.py`, `verifier.py`, and one FastAPI route using `unittest.mock` / `monkeypatch` so tests make ZERO real LLM or embedding calls.
- Pin exact versions in `requirements.txt` and add `.env.example`.
- Verify with `python scripts/verify_local.py`.

## Phase 3: Unslop UI & Final Verify (Run in a fresh Kilo Code task)
Use the `unslop` skill on `frontend/app.py`.
- Audit and clean up AI UI tells while keeping all `src/api/main.py` calls unchanged.
- Run `python scripts/verify_local.py` as the final gate.
- Do NOT make live LLM calls; stop once `verify_local.py` exits 0.
