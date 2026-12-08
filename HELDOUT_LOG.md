# Held-out log

| Date | Event | Commit |
|---|---|---|
| 2026-12-08 | 19 claims pre-registered from dev (seed 1) and pushed | 1ede300 |
| 2026-12-08 | Held-out world (seed 301) run once: 19 of 19 claims held, result hash 868d038245f7cd0f | next commit |

Observed, not claimed:
- The dev red team forecast 34% of replays from the held-out world's better screens getting past PAD; 30% did.
- The release gate kept production on held-out: the distilled candidate's FNMR gain (-0.10 points) was not
  non-inferior at 95% (upper bound +0.57 points against a 0.5-point limit).
- The PAD-reject monitor alarmed in the mask week, but masks pass PAD 97% of the time; the extra rejections
  came from the new phone's blurred captures, whose share grew from 3% to 20% of users over the same weeks.
