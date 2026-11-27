# breaking-lab

A marimo notebook that turns BRACE keypoints into a queryable research dashboard.

**Reviewed 2026-11-27** · 2026-06-29 → 2026-08-20 · 5 commits

- **What it is** — uv-managed Python workspace with parquet shards and a DuckDB read lens
- **Focus** — keeping motion experiments reproducible on an M1 until a GPU is actually needed
- **Learning outcome** — slice real keypoints in SQL, chart them, then export checkpoints from molab
- **Innovation** — torch lives in an opt-in extra, so daily boot and dashboard launch never pay the ML import cost
- **Build** — 52 days, 5 commits

## Screenshots / evidence

No captured visual surface — neither the notebook nor the dashboard has a committed capture

## Run

```bash
make boot
make dev
make fetch
make dash
```

## Details

- Git is the sync path to molab; nothing persists on the GPU host
- BRACE ships under S-Lab 1.0 (non-commercial)
