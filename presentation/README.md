# TCPP talk (12 minutes)

`TCPP_presentation.pptx`: 14 slides for the talk plus 5 backup slides, with speaker notes and a timing estimate on each slide (about 12 minutes in total).

NOTE: The slides have been manually edited. Therefore, overwriting them not advised unless build_deck.py is updated to match the current state of the .pptx file.

The results come from the final evaluation of 2026-12-08 (lease 41f8b5d1, scored with `harness.evaluate(final=True)` against the frozen baselines). They were re-scored after the post-evaluation investigation with two runtime changes: the anchor to the nearest calm profiling run (`evaluate_splits.py --anchor`, on every split) and the spill-cost cap (`frozen.CHANGES`). The memory requirement also changed: it is now bounded below at ρ = 1 and at the out-of-memory floor. Scores before the investigation are in `results/evaluation-scores/20261208-044900`, `-044903`, `-060248` and `-060116`, with their figures in `figures-pre-investigation`. The deck before this update is in `results/presentation-backup/`.

| Slide | Content | Source |
| --- | --- | --- |
| 11 Runtime error by split | TCPP against the best baseline on interpolation, size and regime extrapolation, and how much lower its error is | `results/evaluation-scores/20261208-131614`, `-131617`, `-130844` |
| 12 Per job | TCPP against Ernest per job, size and regime splits | the same `predictions.csv` files |
| 13 Peak memory and uncertainty | Peak-memory error against the best memory baseline per split; memory requirement and interval coverage, which have no baseline | the same, plus `-130857` (sweep) |
| 14 Takeaways | Headline result and limitations | |
| 15–16 Backup | Every baseline; the memory sweep per job | |
| 17 Backup | Memory sweep runs against TCPP's memory requirement | `results/evaluation-scores/figures-final/sweep.png` |
| 18 Backup | Runtime against input size per job | `results/evaluation-scores/figures-final/size_by_job.png` |
| 19 Backup | Where TCPP fell short, the causes and the changes | the investigation of 2026-12-08 (ARCHITECTURE.md, Budget plan) |

## Rebuilding

Numbers live in `results.json`; wording and layout in `build_deck.py`. After changing either:

```bash
uv run --no-project --with python-pptx --with xlsxwriter python presentation/build_deck.py
```

Rebuilding overwrites the .pptx, so make lasting changes in `build_deck.py` or `results.json`, not in PowerPoint.
