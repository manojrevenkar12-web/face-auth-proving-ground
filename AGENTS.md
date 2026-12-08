# AGENTS.md

How to work in this repository, for people and coding agents.

## What this is

On-device face verification (selfie against an enrolment image) with presentation-attack detection, and the
process around it that a biometric team ships by: classical quality gates, int8 models within a phone
budget, operating points chosen on calibration identities, per-cohort release gates, label-free production
monitors, a red-team sweep, and a duplicate check whose threshold scales with the enrolled population.
Every face is synthetic (`src/fap/world/faces.py`), so the truth is always known.

## Invariants

1. **No real faces.** No real-face dataset, image or embedding enters the repository or the code. The hook
   refuses the common dataset names.
2. **Thresholds come from calibration identities.** Matcher, PAD, quality-gate and duplicate-check
   thresholds are fitted on dev calibration identities (`fap calibrate`) and frozen in
   `models/operating_points.json`. Test and held-out identities never move a threshold.
3. **Serving sees images, not truth.** Code under `src/fap/serving/` and the production simulation's decisions use
   images, model outputs and thresholds only, never identities, attack labels or capture conditions.
4. **The mask attack is never trained on.** It exists to test generalisation, novelty monitoring and the
   red-team sweep. Training data holds live, print and replay only.
5. **Held-out runs once.** `fap heldout` writes `results/heldout.lock` before it runs and refuses a second
   run. Claims in `configs/claims.yml` are written from dev, committed and pushed first. Failed claims stay.
6. **Settings live in config.** Budgets, operating points, release rules, incidents and attack ranges are in
   `configs/`, not in code.
7. **Generated files are generated.** `README.md`, `docs/charts/` and `docs/samples/` come from `fap readme`.
8. **Machine-dependent numbers are reported, not claimed.** Latency and throughput vary by CPU; they are
   excluded from the result hash and from every claim. Budgets gate on MACs and weight bytes.

## Commands

```bash
uv sync && uv pip install "torch==2.15.*" --index-url https://download.pytorch.org/whl/cpu
cargo build --release --manifest-path kernels/hamming/Cargo.toml
uv run pytest -q
uv run ruff check src tests tools && uv run ruff format --check src tests tools && uv run pyright
uv run fap train            # ~20 min on 2 CPUs; weights are committed, so usually not needed
uv run fap calibrate
uv run fap dev              # renders data/ on first run, then evaluates (~10 min)
uv run fap claims
uv run fap readme
uv run fap serve --port 8080
```

## Conventions

- Python 3.13, uv, ruff (line length 120), pyright basic; Rust 2021 edition for the kernel, no dependencies.
- Biometric vocabulary from ISO/IEC 19795 and 30107-3: FMR, FNMR, APCER, BPCER, FPIR, FNIR.
- Every rate is reported with the population it was measured on; intervals resample identities, not images.
- ADRs in `docs/adr/` for decisions that change what the system guarantees.
