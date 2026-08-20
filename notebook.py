import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd

    REPO = Path.cwd()
    _src = REPO / "src"
    if _src.exists() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

    from breaking_lab import keypoint_db, normalize_pose  # noqa: E402

    return REPO, keypoint_db, mo, normalize_pose, np


@app.cell
def _(REPO, mo):
    # Design system: inject tokens + component classes.
    _css = (REPO / "theme.css").read_text() if (REPO / "theme.css").exists() else ""
    mo.Html(f"<style>{_css}</style>")
    return


@app.cell
def _(REPO, keypoint_db):
    # DuckDB read-lens over the committed parquet shards. Counts + slices run as SQL
    # straight off disk — no 334k-row pandas materialization just to show a stat.
    con = keypoint_db(REPO / "data" / "keypoints")
    totals = con.sql(
        "SELECT count(*) AS frames, count(DISTINCT video_id) AS videos, "
        "count(DISTINCT year) AS years FROM keypoints"
    ).df().iloc[0]
    return con, totals


@app.cell
def _(mo, totals):
    _has = int(totals.frames) > 0
    _frames = f"{int(totals.frames):,}" if _has else "—"
    _vids = f"{int(totals.videos):,}" if _has else "—"
    _years = f"{int(totals.years)}" if _has else "—"
    _state = "live" if _has else "run `make fetch`"
    mo.Html(
        f"""
        <div class="bl-hero">
          <span class="bl-pill">BRACE · keypoints · {_state}</span>
          <h1>breaking<span class="bl-mark">·</span>lab</h1>
          <p>Motion research over the BRACE breakdancing dataset —
             prototype on the M1, burst to molab's Blackwell when it's time to train.</p>
          <div class="bl-stat-row">
            <div class="bl-stat"><div class="bl-num">{_frames}</div><div class="bl-lbl">frames</div></div>
            <div class="bl-stat"><div class="bl-num">{_vids}</div><div class="bl-lbl">videos</div></div>
            <div class="bl-stat"><div class="bl-num">{_years}</div><div class="bl-lbl">years</div></div>
          </div>
        </div>
        """
    )
    return


@app.cell
def _(con, mo):
    # Filter axes built from the data itself. `move` (toprock/footwork/powermove) is
    # the axis that actually matters for breaking — the dataset's reason to exist.
    _years = con.sql("SELECT DISTINCT year FROM keypoints ORDER BY year").df()["year"].tolist()
    _moves = (
        con.sql("SELECT DISTINCT move FROM keypoints WHERE move IS NOT NULL ORDER BY move")
        .df()["move"]
        .tolist()
    )
    year_sel = mo.ui.dropdown(["all", *_years], value="all", label="year")
    move_sel = mo.ui.dropdown(["all", *_moves], value="all", label="move")
    mo.hstack([year_sel, move_sel], justify="start", gap=1)
    return move_sel, year_sel


@app.cell
def _(move_sel, year_sel):
    # Compose a WHERE clause from the dropdowns. Values come from our own DISTINCT
    # query, so direct interpolation is safe (no external input).
    _parts = []
    if year_sel.value != "all":
        _parts.append(f"year = '{year_sel.value}'")
    if move_sel.value != "all":
        _parts.append(f"move = '{move_sel.value}'")
    where_clause = (" WHERE " + " AND ".join(_parts)) if _parts else ""
    return (where_clause,)


@app.cell
def _(con, mo, move_sel, where_clause, year_sel):
    sel = con.sql(
        "SELECT year, video_id, move, segment, frame "
        f"FROM keypoints{where_clause} ORDER BY video_id, frame"
    ).df()
    mo.vstack(
        [
            mo.md(
                f"**{len(sel):,}** frames match · year **{year_sel.value}** · "
                f"move **{move_sel.value}** · {sel['video_id'].nunique()} videos"
            ),
            mo.ui.table(sel.head(500), pagination=True),
        ]
    ) if len(sel) else mo.md(
        "> No keypoints yet. Run **`make fetch`** to download + compact BRACE into "
        "`data/keypoints/*.parquet` (small enough to commit straight into git)."
    )
    return


@app.cell
def _(mo):
    # Training is gated behind a button + mo.stop so marimo's reactivity never
    # re-fires a long run when an unrelated cell changes. This is THE idiom.
    run = mo.ui.run_button(label="▶ train (needs `uv sync --extra ml`)")
    run
    return (run,)


@app.cell
def _(con, mo, normalize_pose, np, run, where_clause):
    mo.stop(not run.value, mo.md("_Press the button to start a training step._"))

    # Pull a batch through the SAME filter, straight from DuckDB. Keypoints are stored
    # flat (51 = 17×3); recover poses with reshape(-1, 17, 3), drop the score column.
    _rows = con.sql(f"SELECT keypoints FROM keypoints{where_clause} LIMIT 256").df()
    mo.stop(len(_rows) == 0, mo.md("_No data for this filter — run `make fetch` or widen it._"))

    # Heavy deps imported lazily so the daily dashboard boot never pays for torch.
    import torch  # noqa: F401

    _poses = np.stack(_rows["keypoints"].to_list()).reshape(-1, 17, 3)
    _norm = normalize_pose(_poses[..., :2])
    mo.md(
        f"Normalized **{_norm.shape[0]:,}** poses → canonical skeleton space "
        f"`{_norm.shape}`. Wire your synthesis model in here."
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    **molab / Blackwell** — push to GitHub, open the synced molab notebook,
    toggle the GPU (specs button in the header), then run training as a script:
    `python notebook.py`. Export checkpoints via `mo.download(...)` or push to
    HF/R2. Nothing important lives on molab — git is the source of truth.
    """)
    return


if __name__ == "__main__":
    app.run()
