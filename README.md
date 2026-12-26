# CoAct-SLM

Unified pretraining of **context-reactive** and **cooperative** multi-agent Small Language Models (SLMs).

This repository accompanies the manuscript *"Static accuracy hides causal blindness in pretrained multi-agent models"* (Deli Liu, Xiaoping Zhou*, Yu Li — Beijing University of Civil Engineering and Architecture).

## Overview

`CoAct-SLM` (2.08M parameters) uses a four-segment unified state grammar (`CTX`, `SELF`, `PEER`, `TEAM`) and a dual-channel backbone combining **sparse top-$K$ relational attention** with a **global mean-field summary**. Pretraining integrates:
1. **Stage 1 (Individual Context Reaction):** cross-entropy + live Google Gemma 3 (`gemma3:4b`) soft priors + paired counterfactual shift loss ($\Delta\pi$).
2. **Stage 2 (Multi-Agent Cooperation):** masked agent prediction (MAP) + theory-of-mind (ToM) next-action belief + advantage-weighted regression (AWR) + anti-herding regularization.

Evaluated across three orthogonal domains (`EvacCoop`, `CommonsShare`, `GridCoord`), 3-seed replication, leave-one-domain-out (LODO) few-shot transfer, live Google Gemma 3 (`4B`/`12B`) mixed-team cooperation, and zero-shot replay on 20 real buildings from the **Building Data Genome Project 2 (BDG2)**.

## Repository Structure

```text
configs/
  unified_grammar.yaml        # Unified 4-segment grammar & domain specs
src/
  envs/unified_envs.py        # EvacCoop, CommonsShare, GridCoord + CF generator
  data/build_corpus.py        # Corpus generation + live Gemma 3 prior anchors
  models/coact_slm.py         # CoAct-SLM dual-channel Transformer & baselines
  exp/train_and_eval.py       # Main benchmark, LODO, ad-hoc & scaling sweeps
  exp/run_phase2_evals.py     # LODO few-shot & live gemma3:4b mixed teams
  exp/run_phase3_rigor.py     # 3-seed replication, gemma3:12b & BDG2 replay
  viz/pub_style.py            # Times New Roman + STIX publication styling
  viz/plot_fig1_combined.py   # Fig. 1 pure-vector concept & framework schematic
  viz/plot_all_6_figures.py   # Figs. 2–6 consolidated quantitative plots
assets/icons/                 # Open-source SVG icons used in Fig. 1
results/                      # Quantitative JSON outputs from all experiments
data/raw/                     # BDG2 real electricity meter slice (2016-01)
data/processed/               # Gemma 3 JSON soft-prior anchors
figures/                      # Final 6 Times New Roman figures (PDF + PNG)
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Build corpus & live Gemma 3 anchors (requires local Ollama with gemma3:4b)
python src/data/build_corpus.py

# 2. Pretrain and evaluate main benchmark, LODO & model scaling
python src/exp/train_and_eval.py

# 3. LODO few-shot adaptation & live Gemma 3 (4B) mixed teams
python src/exp/run_phase2_evals.py

# 4. 3-seed replication, Gemma 3 (12B) mixed teams & BDG2 external validation
python src/exp/run_phase3_rigor.py

# 5. Reproduce all 6 Times New Roman vector figures (PDF + PNG)
python src/viz/plot_fig1_combined.py
python src/viz/plot_all_6_figures.py
```

## Data Sources

Real hourly building electricity meter profiles for external validation are sourced from the public **Building Data Genome Project 2** (`Miller et al., Scientific Data 2020`, `https://github.com/buds-lab/building-data-genome-project-2`).

## Citation & License

Code is provided for research and reproducibility purposes. No manuscript drafts are included in this repository.
