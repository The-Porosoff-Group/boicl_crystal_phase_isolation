# BO-ICL for Cubic MoC Phase Isolation

Language-model-guided Bayesian optimization (BO-ICL) of Mo–sucrose carburization, maximizing the
cubic α-MoC (Fm3̄m) weight fraction from Rietveld refinement, benchmarked against a
Gaussian-process baseline.

---

## Campaigns

Two arms run side by side on the same design space. They share **only the eight seed runs**;
each arm is trained on the seeds plus its own rounds, never the other arm's.

| Arm | Notebook | Surrogate | Acquisition |
|---|---|---|---|
| **BO-ICL** (`boicl`) | `campaigns/BOICL.P/cubic_MoC_boicl_reproduce.ipynb` | GPT-4o few-shot forward model + inverse-design proposer | set in `ask(aq_fxn=...)` |
| **GP baseline** (`gp_bo`) | `campaigns/GP_onehot.P/cubic_MoC_gp_bo.ipynb` | ARD Matérn-5/2 GP on six explicit features, MCMC hyperparameters | EI, or greedy when `GREEDY = True` |

`cubic_MoC_boicl.ipynb` (repo root) is the earlier **T1** campaign (EI, three seeds), kept for
reference. It uses its own dataset, `dataset/Metal_Sucrose_DesignSpace_fr_T1.xlsx`.

Both current notebooks append to the shared log `campaigns/campaign_log.csv` and draw
`campaigns/campaign_tracking.png`.

---

## Design space

`dataset/Metal_Sucrose_DesignSpace_fr_T2_extended.xlsx`, sheet `Design Space`:
38 × 3 × 5 × 3 × 3 × 2 = **10,260** procedures.

| Parameter | Levels |
|---|---|
| Carburization temperature | 450–900 °C (38 levels) |
| Ramp rate | 5, 10, 15 °C/min |
| Hold time | 0.5, 2, 5, 10, 20 h |
| Gas flow | 30, 60, 100 sccm |
| AMT : sucrose (g/g) | 1:0.5, 1:1, 1:2 (ratio column 2.0, 1.0, 0.5) |
| Gas | H₂, N₂ |

Fixed: 1 g ammonium heptamolybdate tetrahydrate, 120 °C drying (24 h), 212 µm sieve, 0.6 g
charge, N₂ cooling, 1% O₂/N₂ passivation.

---

## Running a round

**BO-ICL.** Add the measured result to `completed_prompt_labels` (cell 5), then run all cells.
Cell 5 writes every labelled run into the workbook. The `ask()` cell prints the next
procedure, and the next cell saves the scored sub-pool to `campaigns/BOICL.P/subpool_round<N>.csv`.
Cell 0 re-imports `boicl` from this repo each run, so edits to `boicl/*.py` always take effect.

**GP baseline.** Add the result to `RESULTS` (section 1) with a `GP<N>` run ID, then run all
cells. Section 9 prints the procedure and a paste-ready `RESULTS` line, and saves the ranked
shortlist to `campaigns/GP_onehot.P/candidates_round<N>.csv`. Section 1 checks that the
seed values match the workbook.

Not detected = 0.0 wt% α-MoC with esd 2.0 wt% (about twice the detection limit), in both arms.

---

## Repository layout

```
boicl/                      BO-ICL package (local; notebooks import this copy)
  asktell.py                AskTellFewShotTopk: forward/inverse prompts, example selectors, ask/tell
  aqfxns.py                 acquisition functions (EI, log-EI, PI, UCB, greedy)
  llm_model.py              OpenAI completion wrapper and predictive distributions
  pool.py                   candidate pool: OpenAI embeddings, FAISS index, MMR sampling
BOICL_docs/                 system prompts (forward; inverse T1; inverse T2)
campaigns/
  BOICL.P/                  BO-ICL notebook, sub-pools per round, raw XRD for round 9
  GP_onehot.P/              GP notebook, candidate shortlists per round, raw XRD for round 9
  Trajectory_1_with_seeds_EI_acq/   raw XRD for the T1 campaign
  Synthetic/                synthetic-benchmark observations
  campaign_log.csv          proposals and predictions, both arms
dataset/                    design-space workbooks (T2 extended, T1) and the synthetic benchmark
xrd/                        SmartLab instrument parameters and reference CIFs
archive/                    figures, re-refinement outputs, embedding-comparison notebook
```

---

## Setup

```bash
conda env create -f bo_icl_env.yml      # BO-ICL notebook
conda activate bo_icl
```

Put `OPENAI_API_KEY=...` in `.env` at the repo root. The GP notebook needs only numpy, scipy,
pandas and matplotlib, and makes no API calls.

The pool's embeddings are cached in the repo root (`mo2c_sucrose_repro_t2_*.npy/.faiss/.pkl`
for BO-ICL, `mo2c_sucrose_*` for T1) and in `.emb_cache/`. All of these are gitignored and
rebuilt on first run if missing.

---

## Phase characterization

Powder XRD patterns are refined in GSAS-II against the CIFs in `xrd/Reference cif/`, giving
weight fractions for α-MoC (Fm3̄m), β-Mo₂C (Pbcn), Mo (Im3̄m), MoO₂ (P2₁/c), α-MoO₃ and graphite.
The α-MoC weight fraction is the objective.

---

## Embedding-model comparison

`archive/chemistry_embeddings.ipynb` compares `text-embedding-ada-002`, `text-embedding-3-large`
and MatSciBERT on how well they separate changes in synthesis conditions within Mo-carburization
procedures.

---

## Citation

Forthcoming.
