# CoAct-SLM: A Unified Pretrained Small Language Model for Context-Reactive and Cooperative Multi-Agent Systems

> **Target Venues**: *Patterns* (Cell Press) / *Nature Communications*  
> **Working Directory**: `/home/liudeli/Documents/Paper/multiagent`  
> **Compute Environment**: AMD Radeon 8060S (`gfx1151`, 68.7 GB Unified Memory), PyTorch `2.15.0+rocm10.0`, 32 CPU threads  
> **LLM Teacher & Comparison Family**: Google Gemma 3 (`gemma3:4b`, `gemma3:12b`) via local Ollama *(text-only role; no VL models)*  
> **Typography Standard**: All figures enforce **Times New Roman** + STIX math, Type-42 editable PDF + 300 DPI PNG via [pub_style.py](src/viz/pub_style.py)  
> **Independence Statement**: Completely self-contained study. Uses only publicly published baselines and open empirical benchmarks.

---

## 1. Core Scientific Question & Headline Thesis

Most current multi-agent AI approaches force a trade-off between **context responsiveness** and **cooperative scalability**:
1. **Standard single-agent behavior cloning (SFT/BC)** learns statistical correlations rather than *causal responsiveness* to shifting contexts, failing under exogenous shocks.
2. **Large language model (LLM) agents** supply rich situational priors but are too slow for large-scale population training and frequently collapse into uncoordinated herding.
3. **Domain-specific cooperative MARL** (e.g., MAPPO, QMIX) optimizes teamwork within one fixed task but requires heavy online training and fails to generalize zero-shot across domains or unfamiliar partners.

**Central Hypothesis (`CoAct-SLM`)**:  
*By encoding `[Context | Self | Peer | Team]` into a unified structured grammar and directly pretraining both **(i) counterfactual individual responsiveness** and **(ii) cooperative Theory-of-Mind / role complementarity** into a compact Small Language Model, a single pretrained backbone can exhibit zero-shot cross-domain transfer, robust ad-hoc cooperation with unseen partners (including heterogeneous Gemma 3 LLM agents), and predictable scaling laws.*

---

## 2. Three Orthogonal Representative Scenarios

Rather than testing redundant toy grids, we curate **three concise, high-impact scenarios** that isolate **three orthogonal dimensions** of real-world multi-agent intelligence, enabling clean **Leave-One-Domain-Out (LODO)** zero-shot transfer:

| Scenario | Core Capability Dimension | Individual Context → Reaction | Multi-Agent Cooperation | Empirical / Real-World Anchoring |
| :--- | :--- | :--- | :--- | :--- |
| **`EvacCoop`** (Cooperative Emergency Evacuation) | **Spatial–Dynamic Reaction & Altruistic Division of Labor** | Hazard shifts (blocked exit A/B), alarm urgency, personal vulnerability (mobile vs. senior) → reroute or shelter | Yield bottleneck to vulnerable peers, balance split across exits (anti-herding), assist & broadcast hazard alerts | Pedestrian bottleneck fundamental diagram & published evacuation speed distributions |
| **`CommonsShare`** (Shared-Resource Commons Allocation) | **Social Dilemma Reasoning, Reciprocity & Free-Rider Resilience** | Pool stock scarcity, regeneration rate, personal urgency, observed peer norm → conserve, fair-share, or withdraw | Conditional reciprocity, resisting tragedy of the commons under scarcity, warning/compensating free-riders | Published behavioral economics cooperation & public-goods/CPR contribution curves (Ostrom literature) |
| **`GridCoord`** (Prosumer Energy Grid Coordination) | **Temporal Load Balancing & Staggered Complementarity** | Real-time price/grid load, solar surplus, battery state-of-charge, household deadline → run, defer, shed, or share | Staggered task deferral & peer energy sharing to keep aggregate load under transformer capacity | Open smart-meter diurnal load & residential solar/EV timing distributions |

---

## 3. Unified Representation & Model Architecture

### 3.1 Four-Segment Structured Grammar
At each step $t$, agent $i$ receives a compact 4-segment state plus 8 continuous differentiable scalars:
$$x_t^{(i)} = \big[\underbrace{\mathrm{CTX}_t}_{\text{domain, shock, scarcity/load}},\; \underbrace{\mathrm{SELF}_t^{(i)}}_{\text{role, vulnerability, disposition, history}},\; \underbrace{\mathrm{PEER}_t^{(i)}}_{\text{summary + top-}K\text{ relational cues}},\; \underbrace{\mathrm{TEAM}_t}_{\text{goal slot, remaining cap, phase}}\big]$$

### 3.2 Dual-Channel Cooperative Backbone
- **Causal Self-History Encoder**: Pre-Norm Transformer backbone over agent trajectory.
- **Dual-Channel Interaction Block** (key architectural distinction vs. pure mean-field pooling):
  1. *Sparse Relational Attention* over top-$K$ salient teammates (learns targeted yielding, assistance, reciprocity, and role pairing);
  2. *Global Mean-Field Summary* over the full group (preserves $O(N)$ scaling and tracks aggregate load/density).
- **Three Factorized Heads**:
  1. `Action` head (6 unified semantic slots mapped per domain);
  2. `Intent / Message` head (8 compact discrete cooperative signals);
  3. `Teammate Belief (ToM)` auxiliary head (predicts neighbor next action & intent).

---

## 4. Three-Stage Native Pretraining Paradigm

### Stage 1 — Context-Reactive Individual Pretraining
- **Standard Cross-Entropy** over trajectories.
- **Gemma 3 Soft-KL Distillation**: Queries local `gemma3:4b` and `gemma3:12b` (text prompts with strict JSON output) for calibrated situational action distributions on high-stakes context states.
- **Counterfactual Reaction Loss ($\mathcal{L}_{\mathrm{CF}}$)**: Paired perturbations $(c, c')$ changing a single causal variable (e.g., exit A blocked, pool drops below 25%, grid load spikes above 90%) train the model to match the *directional shift* in action distribution $\Delta \pi$ while remaining invariant to irrelevant distractor changes.

### Stage 2 — Cooperative & Theory-of-Mind Pretraining
- **Masked Agent Prediction ($\mathcal{L}_{\mathrm{MAP}}$)**: Randomly mask a subset of teammate actions/intents in a joint rollout and predict what the *missing teammate should do* to fulfill the team goal.
- **Teammate Belief / ToM Loss ($\mathcal{L}_{\mathrm{ToM}}$)**: Auxiliary supervision predicting peers' next-step action and intent from local latent representations.
- **Anti-Herding & Role Complementarity Loss ($\mathcal{L}_{\mathrm{comp}}$)**: Penalizes redundant crowding on limited slots/exits/time-steps and rewards capability–role matching.
- **Advantage-Weighted Regression (AWR)**: Reweights imitation updates by $\exp(A_{\mathrm{team}} / \beta)$ so cooperative trajectories dominate selfish/failing ones.

### Stage 3 — Lightweight Ad-Hoc Teamwork Alignment
- Short closed-loop self-play with **mixed unseen partners** (heuristic rules, greedy free-riders, noisy/failed teammates) using a counterfactual advantage baseline so the model adapts seamlessly without losing Stage 1–2 general responsiveness.

---

## 5. Experimental Plan & Published Baseline Matrix

### Baselines (All Publicly Published — Zero Unpublished References)
1. `Rule / Heuristic` (domain-specific non-learning policy)
2. `GRU-BC` (recurrent single-agent behavioral cloning)
3. `Causal Transformer-SFT` (standard CE only; no $\mathcal{L}_{\mathrm{CF}}$, no Stage 2)
4. `MF-Attention / MF-MARL` (Yang et al., ICML 2018 mean-field coupling idea)
5. `MAPPO` / `QMIX` (standard CTDE cooperative MARL trained per domain)
6. `Zero-Shot Gemma 3 (4B / 12B)` (direct LLM multi-agent prompting baseline)

### Internal Component Ablations
- `No-CF` (remove counterfactual reaction loss)
- `Stage 1 Only` (context reaction, no cooperative pretraining)
- `Stage 1 + MAP` (add Masked Agent Prediction)
- `Stage 1 + MAP + ToM` (add Theory-of-Mind belief loss)
- `Stage 1 + 2 (Full Pretrain)` (add complementarity/anti-herding + AWR)
- `Stage 1 + 2 + 3 (CoAct-SLM Full)` (add Ad-hoc alignment)

### Core Figures & Tables (All Times New Roman)
1. **Fig. 1**: Conceptual architecture (`[CTX | SELF | PEER | TEAM]`, dual-channel interaction, 3-stage pretraining) & 3 orthogonal scenarios.
2. **Fig. 2**: Main benchmark & component ablation across `EvacCoop`, `CommonsShare`, and `GridCoord` (5 training seeds, paired Wilcoxon tests, 95% CIs).
3. **Fig. 3**: **Context Responsiveness & Counterfactual Elasticity** — response curves under sudden shocks (exit blockage, scarcity crash, grid peak) + Responsiveness–Cooperation phase diagram.
4. **Fig. 4**: **Leave-One-Domain-Out (LODO) Zero-Shot Cross-Domain Transfer** — pretrain on 2 domains, test zero-shot & few-shot on the 3rd unseen domain.
5. **Fig. 5**: **Ad-Hoc Partner & Live Gemma 3 Mixed-Team Generalization** — cooperate with unseen rule agents, free-riders, and live `gemma3:4b`/`gemma3:12b` agents + latency/throughput scaling.
6. **Fig. 6**: **Pretraining Scaling Laws** — dataset scale, model capacity (e.g., 0.5M / 2M / 8M / 20M params), and counterfactual-pair ratio vs. reaction elasticity & cooperative welfare.

---

## 6. Execution Roadmap

- [x] Verify AMD ROCm PyTorch environment & local Google Gemma 3 models (`gemma3:4b`, `gemma3:12b`)
- [x] Create project skeleton, [unified_grammar.yaml](configs/unified_grammar.yaml), and Times New Roman [pub_style.py](src/viz/pub_style.py)
- [ ] **Phase 1**: Implement the 3 unified multi-agent environments (`EvacCoop`, `CommonsShare`, `GridCoord`) with oracle/expert planners & counterfactual pair generator
- [ ] **Phase 2**: Collect Gemma 3 (`4b`/`12b`) soft-label anchors on key context states & build unified pretraining dataset
- [ ] **Phase 3**: Implement `CoAct-SLM` (dual-channel Transformer) + Stage 1/2/3 trainer + all baselines (`GRU-BC`, `Transformer-SFT`, `MF-MARL`, `MAPPO`)
- [ ] **Phase 4**: Run main 5-seed benchmark, full ablation, LODO zero-shot transfer, Ad-hoc Gemma 3 mixed-team evaluation, and Scaling Law sweeps
- [ ] **Phase 5**: Generate Times New Roman publication figures (PDF + PNG) and draft manuscript for *Patterns* / *Nature Communications*
