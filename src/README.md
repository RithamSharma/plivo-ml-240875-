# Search code

CPU only, fully offline, Kokoro frozen throughout. Resemblyzer is the only
pretrained helper. `starter/` is left untouched so `blend.py` remains a
reproducible baseline; everything here imports `synth`/`similarity` from it.

## Setup

```bash
brew install espeak-ng
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "setuptools<81" "torch>=2.4,<3" "numba==0.60.*" "llvmlite==0.43.*" \
  "kokoro==0.9.4" "resemblyzer==0.1.4" "soundfile>=0.12" \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
python starter/setup_env.py --check     # must print READY
```

## Pipeline

Run from inside `src/`. `calibrate.py` must run first — everything else reads
its cache.

```bash
python calibrate.py          # ~4 min: reference embeddings, 54-voice ranking on
                             # 14 sentences, stock-voice manifold statistics
python analyze_terms.py      # which fitness terms predict held-out score
python fitness.py --audit    # penalties must be ~0 on the 54 clean stock voices

python stage1_blend.py       # convex blends, halves decoupled  -> runs/stage1.pt
python stage2_cmaes.py       # CMA-ES over blend + PCA delta    -> runs/stage2.pt
python stage3_grad.py        # gradient polish through the frozen model -> runs/stage3.pt

python evaluate.py --candidates stage1=../runs/stage1.pt stage2=../runs/stage2.pt
python listen.py --candidates final=../voice.pt --stock hf_beta,zm_yunxia
python make_summary.py       # regenerates ../SUMMARY.html from the run logs
```

Ablations (each changes exactly one thing):

```bash
python stage1_blend.py --coupled --run stage1_coupled --out ../runs/stage1_coupled.pt
python stage2_cmaes.py --sim_only          --run abl_simonly     --gens 20
python stage2_cmaes.py --no_timbre_delta   --run abl_no_timbre   --gens 20
python stage2_cmaes.py --no_prosody_delta  --run abl_no_prosody  --gens 20
python stage2_cmaes.py --one_sentence      --run abl_1sent       --gens 20
python stage3_grad.py --grad_report        # per-half gradient magnitudes only
```

`TTS_WORKERS=n` overrides the worker count (default `min(7, cores-2)`).

## Modules

| file | role |
|---|---|
| `paths.py` | paths, `KOKORO_DIR`, log silencing |
| `evalset.py` | **the evaluation protocol** — FIT/VAL sentence split and FIT/VAL reference-clip split |
| `audio_metrics.py` | numpy acoustic descriptors: F0, LTAS, flatness, HF ratio, periodicity, jitter, pause structure, envelope modulation |
| `voicespace.py` | **the search space** — decoupled per-half blend + row-broadcast PCA delta, 38 params |
| `fitness.py` | composite fitness, stock-manifold z-hinges, hard gates, `--audit` |
| `analyze_terms.py` | regresses each fitness term against held-out score |
| `calibrate.py` | one-off cache: reference features, 54-voice features, manifold stats |
| `worker.py` / `pool.py` | one frozen Kokoro + Resemblyzer per process, 1 torch thread each |
| `driver.py` | theta → tensor → audio → fitness, caching, JSONL run logs |
| `cmaes.py` | self-contained CMA-ES (numpy only) |
| `stage1_blend.py` | convex blend search |
| `stage2_cmaes.py` | CMA-ES search + all ablation switches |
| `torch_encoder.py` | differentiable Resemblyzer front-end; `python torch_encoder.py` verifies it against the official encoder |
| `kokoro_grad.py` | differentiable forward through the **frozen** Kokoro model |
| `stage3_grad.py` | gradient polish + the per-half gradient measurement |
| `evaluate.py` | held-out scoring, gates, bootstrap; writes `runs/evaluation.{md,json}` |
| `listen.py` | builds the A/B listening page |
| `make_summary.py` | regenerates `SUMMARY.html` from the logs |

## Two things worth knowing before reading the code

**Workers return features, not fitness.** A worker hands back the per-sentence
Resemblyzer embedding plus acoustic descriptors; the driver turns those into a
scalar. That means the fitness function can be re-weighted, or a
similarity-only ablation run, over already-computed results without
re-synthesizing anything.

**Every perturbation is broadcast across all 510 rows.** Kokoro reads exactly
one row per chunk (`pack[len(ps)-1]`), so a per-row perturbation optimizes the
rows your eval sentences happen to hit and leaves the rest as noise. This is
the single most important constraint in `voicespace.py`.
