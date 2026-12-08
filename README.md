# face-auth-proving-ground

On-device face verification with presentation-attack detection, and the engineering a biometric team ships
it with: classical quality gates, int8 models inside a phone budget, operating points chosen on calibration
identities, releases gated per skin tone and phone tier, label-free production monitors, a red-team sweep that
finds where attack detection breaks, and a duplicate check whose threshold scales with the enrolled population.
Every face is synthetic, so every failure can be traced to the factor that caused it.

The held-out worlds have not run yet; the numbers below are from the dev worlds.

![Synthetic faces: enrolment capture, high-end, mid-range and low-end phone, then print, replay and mask attacks](docs/samples/faces.png)

*Each row is one synthetic person: enrolment capture, three phone tiers, then a print, a screen replay and a mask.*

## Dashboard (dev test identities)

| | Result |
|---|---|
| False non-match rate at the operating point | **4.65%** (95% interval 4.03% to 5.37%), at a measured FMR of 0.10% (target 0.10%) |
| Hardest cohort | darkest tone, low-end phone at 19.7%; low-light captures 18.1% |
| Whole flow (quality gate, PAD, match) | **5.44%** of genuine users rejected, 1.10 captures per authentication; 7.17% without the quality gate |
| Screen replays that get in | **2.2%** with PAD, 76.7% without |
| Prints that get in | **18.2%** with PAD, 53.8% without |
| Masks (never trained on) that get in | **39.8%**: the open gap |
| Phone budget, both models | 104 kB int8 against 325 kB fp32; FNMR 4.65% int8 against 4.73% fp32 |
| Release gate | ships **Distilled from the wide network**; blocks a candidate with a better aggregate whose false matches rise 1.6x for one skin tone |
| Duplicate check | a reused 1:1 threshold flags 62.1% of new people at 1,000 enrolled; the scaled threshold keeps 1% and misses 1.4% of returning people at 20,000 |
| New phone model with heavy noise reduction | caught 1 week later by the per-device monitor, 2 weeks later by the all-traffic monitor |

## The problem

A face system that works on a benchmark fails in the field for reasons a benchmark does not vary: cheap
cameras in low light, a candidate model that is better on average and worse for one group, an attacker with a
better screen than the training data had, a phone model that ships with aggressive noise reduction, and a
uniqueness check that quietly stops working as the user base grows. This repository builds the system and the
process around it, then measures each of those failures with the truth known.

## What is in it

| Piece | What it does | Where |
|---|---|---|
| Synthetic world | Identities as geometry and skin texture; captures through pose, light, exposure, colour, blur, sensor noise, JPEG, occlusion; print, screen-replay and mask attacks | `src/fap/world/faces.py` |
| Embedder | MobileNet-style network with a global depthwise head, trained with an additive angular margin (ArcFace); softmax, margin 0.7, wider, skewed-data and distilled variants for comparison | `src/fap/models/` |
| Presentation-attack detection | Hand features (Fourier peaks for moire and halftone, dynamic range, colour spread, LBP entropy) and a small CNN, combined by a logistic layer | `src/fap/quality/measures.py`, `calibrate.py` |
| Quality gate | Predicts a failed match from capture quality and asks for a retake, within an 8% retake budget | `src/fap/evaluation/calibrate.py` |
| int8 | Static post-training quantization for the ARM mobile backend; budget in MACs and weight bytes | `src/fap/models/quantize.py` |
| Release gate | Paired comparison with production on the same selfies: aggregate non-inferiority, every cohort, per-tone FMR, budget | `src/fap/lab/evaluate.py` |
| Monitoring | Twelve unlabelled production weeks; all-traffic and per-device reject rates, PAD rejects, novelty | `src/fap/monitoring/weeks.py` |
| Red team | Sweeps the attacker's screen and printer quality to find where PAD breaks | `src/fap/evaluation/redteam.py` |
| Duplicate check | 1:N against 20,000 enrolments; threshold from a fitted impostor tail; binary codes searched by a Rust kernel; a secret-shared Hamming distance | `src/fap/dedup/`, `kernels/hamming/`, `src/fap/privacy/mpc.py` |
| Service | FastAPI: verify, enrol with duplicate refusal, duplicate lookup, metrics | `src/fap/serving/app.py` |

## Matching

![DET curves](docs/charts/det.svg)

![FNMR by skin tone and phone tier](docs/charts/cohorts.svg)

At the operating point the production model rejects 4.65% of genuine selfies. At the stricter FMR of 1 in
10,000 it rejects 18.5% (measured FMR 8.7e-05). Low-end phones in low light carry most of the errors.

## Presentation attacks

![APCER by attack and design](docs/charts/pad.svg)

At a 2% live-rejection budget (measured BPCER 2.4%), the hybrid accepts 3.8% of replays and
31.8% of prints. The CNN alone accepts 6.5% and 49.3%, the hand features alone
13.8% and 66.5%. The mask was never in training and gets through 98.3% of the time.

![Red team: replays](docs/charts/redteam_replay.svg)

![Red team: prints](docs/charts/redteam_print.svg)

Training replays had moire amplitude 0.05 to 0.12. The sweep shows detection collapsing below about 0.05.
From the sweep alone, a screen with amplitude 0.025 to 0.06 (the held-out world's better screens) should get
through about 34.5% of the time, against 4.4% in the trained range.

## The whole flow

Each authentication is capture, quality gate (up to two retakes), PAD, then match. The quality gate cuts
genuine rejections from 7.17% to 5.44% at 1.10 captures per authentication. PAD costs genuine users
2.88% to 5.44% and stops most replays and prints; it does not stop masks.

## Releases

| Candidate | FNMR | vs production (95% CI) | Regressed cohorts (99%) | MACs | int8 bytes | Gate |
|---|---|---|---|---|---|---|
| Normalised softmax (m=0) | 17.15% | +12.50 pts (+11.42 to +13.65) | all 10 | 2.9 M | 70 kB | blocked: worse overall, a group got worse |
| ArcFace m=0.7 | 97.60% | +93.02 pts (+92.16 to +93.77) | all 10 | 2.9 M | 70 kB | blocked: worse overall, more false matches for a skin tone, a group got worse |
| 1.5x wider network | 4.04% | -0.60 pts (-1.19 to +0.03) | none | 6.0 M | 114 kB | blocked: over the compute budget |
| No low-light augmentation, half the darkest-tone people | 3.56% | -1.08 pts (-1.68 to -0.51) | none | 2.9 M | 70 kB | blocked: more false matches for a skin tone |
| Distilled from the wide network | 4.42% | -0.23 pts (-0.85 to +0.35) | none | 2.9 M | 70 kB | **passes** |

| Release process | Ships | FNMR | Worst cohort | Worst skin-tone FMR vs production | MACs |
|---|---|---|---|---|---|
| Ship the best aggregate FNMR | No low-light augmentation, half the darkest-tone people | 3.56% | darkest tone, low-end phone 15.1% | 1.63x | 2.9 M |
| Best aggregate that fits the phone budget | No low-light augmentation, half the darkest-tone people | 3.56% | darkest tone, low-end phone 15.1% | 1.63x | 2.9 M |
| **Full gate** (budget, non-inferiority, every cohort, cohort FMR) | Distilled from the wide network | 4.42% | darkest tone, low-end phone 15.1% | 1.13x | 2.9 M |

## Duplicate check at scale

![Duplicate check](docs/charts/dedup.svg)

| People enrolled | False flags, 1:1 threshold reused | Scaled threshold | False flags | Missed returning people |
|---|---|---|---|---|
| 1,000 (measured) | 62.1% | 0.914 | 1.1% | 0.0% |
| 2,000 (measured) | 81.0% | 0.926 | 0.8% | 0.0% |
| 5,000 (measured) | 94.5% | 0.941 | 0.6% | 0.0% |
| 10,000 (measured) | 98.5% | 0.951 | 0.7% | 0.6% |
| 20,000 (measured) | 99.8% | 0.961 | 0.2% | 1.4% |
| 100,000 (extrapolated) | 100.0% | 0.981 | 1.0% by construction | 21.9% |
| 1,000,000 (extrapolated) | 100.0% | no cosine reaches it | – | 100% |
| 10,000,000 (extrapolated) | 100.0% | no cosine reaches it | – | 100% |
| 100,000,000 (extrapolated) | 100.0% | no cosine reaches it | – | 100% |

Searching 256-bit codes instead of embeddings costs accuracy: at the same 1% false-flag rate on 20,000 people,
codes miss 7.0% of returning people against 0.3% for embeddings. The Rust kernel searches
codes at about 189 M comparisons a second on one core, against 23 M for numpy (machine dependent).
The two-party secret-shared Hamming distance agrees exactly with the plaintext distance.

## Production monitoring

![Monitoring weeks](docs/charts/monitoring.svg)

A new phone model rolls out from the marked week; its reject rate is several times the others'. The
per-device monitor alarms 1 week later, the all-traffic monitor 2 weeks later. The mask wave is caught by
the PAD-reject monitor: never, and by the novelty monitor: never. False alarms before either
incident: 0.

## Findings

1. **Margin matters, and too much margin breaks training.** The normalised softmax rejects several times more
   genuine users than ArcFace at the same FMR; a margin of 0.7 with ten images per person never converges.
2. **Average improvements hide group regressions.** The candidate trained without low-light augmentation and
   with half the darkest-tone people has a better aggregate FNMR (3.56%) and raises false matches for one
   skin tone 1.6x. Shipping on the aggregate, with or without a budget check, would ship it.
3. **The phone budget decides as much as accuracy.** The wider network is the most accurate candidate and does not
   fit. Distilling it into the production-sized network keeps the budget; the gate ships it only when the
   improvement holds on every cohort and per-tone FMR.
4. **Attack detection fails at the edge of its training data.** Replays with weaker moire than training get
   through, and the red team predicts by how much before any held-out data is seen. Masks, never trained on,
   get through almost always, and neither PAD rejects nor the novelty monitor notice them. That gap needs attack
   data, not a threshold.
5. **A face alone cannot carry uniqueness at scale here.** The 1:1 threshold flags most newcomers at 1,000
   people. A scaled threshold holds false flags at 1% but misses 21.9% of returning people at 100,000
   (extrapolated), and from 1,000,000 people no cosine threshold reaches the target at all. That is the
   case for iris uniqueness with face for 1:1 authentication.
6. **Slice the monitors.** A device rollout shows in its own slice before it moves the total.

## Pre-registered claims

Written from the dev worlds, committed and pushed before the held-out worlds ran
([configs/claims.yml](configs/claims.yml)). 18 of 19 hold on the dev worlds. Claims 8 and 9 are
the dev red team's forecast for the held-out world's better screens, so claim 8 cannot hold on dev.

| # | Claim | Pre-registered | Dev | Observed | Held |
|---|---|---|---|---|---|
| 1 | The threshold set for FMR 1/1,000 on dev calibration people keeps FMR at most 2/1,000 on new people | <= 0.002 | 0.001016 | 0.001 | yes |
| 2 | Production model rejects at most 7% of genuine selfies at that threshold | <= 0.07 | 0.04646 | 0.0465 | yes |
| 3 | Low-end phones are rejected at least 3x as often as high-end phones | >= 3.0 | 6.953 | 6.953 | yes |
| 4 | The quality gate cuts whole-flow genuine rejections by at least 0.5 points | >= 0.005 | 0.0173 | 0.0173 | yes |
| 5 | int8 adds at most 1 point of FNMR over fp32 | <= 0.01 | -0.00083 | -0.0008 | yes |
| 6 | The hybrid PAD accepts at least 5 points fewer prints than the CNN alone | >= 0.05 | 0.175 | 0.175 | yes |
| 7 | The hybrid PAD accepts at most 45% of prints | <= 0.45 | 0.31833 | 0.3183 | yes |
| 8 | Prediction from the dev red team: better screens get through at least 20% of the time (dev sweep predicts 34%) | >= 0.2 | 0.03833 | 0.0383 | **no** |
| 9 | ...and at most 50% of the time | <= 0.5 | 0.03833 | 0.0383 | yes |
| 10 | Honest negative: masks, never trained on, get past the hybrid PAD at least 85% of the time | >= 0.85 | 0.98333 | 0.9833 | yes |
| 11 | The skewed-data candidate raises false matches for some skin tone by at least 1.25x | >= 1.25 | 1.634 | 1.634 | yes |
| 12 | The release gate blocks the skewed-data candidate | == 0 | 0 | 0 | yes |
| 13 | Reusing the 1:1 threshold flags at least 30% of genuinely new people at 1,000 enrolled | >= 0.3 | 0.6205 | 0.6205 | yes |
| 14 | The scaled threshold (tail fitted on dev) keeps false duplicate flags at most 2% at 20,000 enrolled | <= 0.02 | 0.0025 | 0.0025 | yes |
| 15 | ...while missing at most 5% of returning people at 20,000 | <= 0.05 | 0.014 | 0.014 | yes |
| 16 | 256-bit codes miss at least 2 points more returning people than embeddings at the same false-flag rate | >= 0.02 | 0.0665 | 0.0665 | yes |
| 17 | The secret-shared Hamming distance equals the plaintext distance | == 1 | 1 | 1 | yes |
| 18 | The per-device monitor catches the new phone at least one week before the all-traffic monitor | >= 1 | 1 | 1 | yes |
| 19 | No monitor alarms before either incident | == 0 | 0 | 0 | yes |

## Limits

- All faces, cameras, attacks and incidents are synthetic. Absolute rates do not transfer to real faces; the
  methods and the failure patterns are the point.
- Skin tone here is a rendering colour. Real demographic effects have more causes than reflectance.
- The mask is a simple render: smooth skin, eye holes, an edge. Real masks vary far more.
- The duplicate check is measured to 20,000 people and extrapolated from a fitted tail beyond that.
- The secret-shared distance is a two-party textbook protocol with a trusted dealer, not World's three-party GPU
  system, and it opens the distance, not only a match bit.
- Latency and throughput are measured on whatever machine runs the study; budgets gate on MACs and bytes.

## Run it

```bash
uv sync && uv pip install "torch==2.15.*" --index-url https://download.pytorch.org/whl/cpu
cargo build --release --manifest-path kernels/hamming/Cargo.toml
uv run pytest -q
uv run fap calibrate && uv run fap dev     # dev hash 96295c8c2eaa27c7
uv run fap claims
uv run fap serve --port 8080               # POST /v1/verify {"enrolment": <base64>, "selfie": <base64>}
```

Weights are committed under `models/` with model cards; `uv run fap train` retrains them (about 20 minutes on two
CPU cores). `fap heldout` has run once and refuses a second run.

## Repo map

```
src/fap/world/       synthetic identities, captures and attacks; cached datasets
src/fap/models/      networks, margin loss, training, int8, logistic regression
src/fap/quality/     classical quality and attack measures
src/fap/evaluation/  metrics, dev-only calibration, red team
src/fap/dedup/       binary codes, Rust kernel wrapper, scaling of the duplicate check
src/fap/privacy/     secret-shared Hamming distance
src/fap/monitoring/  production weeks and monitors
src/fap/serving/     FastAPI service
src/fap/lab/         study, claims, report
kernels/hamming/     Rust 1:N search
models/              weights, model cards, frozen operating points
docs/adr/            decisions
```

_Generated by `fap readme` from results/ and docs/README.template.md. Do not edit by hand._
