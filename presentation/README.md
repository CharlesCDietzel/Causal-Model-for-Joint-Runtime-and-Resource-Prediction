# TCPP talk (12 minutes)

`TCPP_presentation.pptx`: 13 slides for the talk plus 1 backup slide, with speaker notes and a timing estimate on each slide (about 11¼ minutes in total).

## Slides waiting on evaluation results

Slides 11, 12, 13 and 14 show **TBD** values and an amber **RESULTS PENDING** tag until their results are filled in.

| Slide | What it needs |
| --- | --- |
| 11 Results: runtime error by split | TCPP and best-baseline runtime MAPE per split, whether each target was met, and a one-line headline |
| 12 Results: memory, uncertainty and cost | Six numbers (peak-memory MAPE, memory-requirement error, two coverage rates, profiling cost, GPU MAPE) and a one-line takeaway |
| 13 Takeaways | Headline result for the conclusion |
| 14 Backup: ablations | Size- and regime-extrapolation MAPE for each ablation |

Slide 10 (evaluation setup) describes the planned evaluation in `ARCHITECTURE.md`. Check it against what actually ran.

## Filling them in

**Option A: rebuild (recommended).** Replace the `null`s in `results.json`, then run:

```bash
uv run --no-project --with python-pptx --with xlsxwriter python presentation/build_deck.py
```

A number is shown as a percentage (`12.3` becomes `12.3%`); a string is shown as written (`"6 runs"`, `"7% / 9%"`). A slide's pending tag disappears once all of its values are filled in. Rebuilding overwrites the .pptx, so make wording changes in `build_deck.py`, not in PowerPoint.

**Option B: edit in PowerPoint.** Right-click the chart on slide 11 and choose Edit Data, then type over each TBD. Delete the shapes named `PENDING_TAG` and `PENDING_CHART_NOTE` (Home > Arrange > Selection Pane). Each pending slide's speaker notes list its steps.
