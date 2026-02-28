# FlowRI Phase 1 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace DiffRI's diffusion objective/sampler with a flow-matching based FlowRI path while keeping graph-structure inference as the core target and maintaining or improving accuracy.

**Architecture:** Keep the existing `diff_models` backbone and edge inference module, but switch training objective from noise prediction to conditional flow matching velocity prediction in FLOW mode. During ODE sampling, infer graph edges once and reuse the same graph across the full integration path with strict mask-consistency projection at each step.

**Tech Stack:** Python 3.10, PyTorch, existing DiffRI codebase (`main_model.py`, `diff_models.py`), `unittest` for lightweight regression tests.

---

### Task 1: Add failing tests for FlowRI behavior (TDD RED)

**Files:**
- Create: `tests/test_flowri.py`

**Step 1: Write failing test for FLOW sampler mask consistency**
- Build a tiny config with `model.sampling='FLOW'` and `feature_layer='sum'`.
- Create synthetic `observed_data`, `cond_mask`, `target_mask`, and `target_list`.
- Call `DiffRI.impute(...)` and assert:
  - Observed positions remain equal to `observed_data`.
  - Returned tensor has expected shape `(B, n_samples, K, L)`.

**Step 2: Write failing test for fixed-graph forward path**
- Instantiate `diff_models`.
- Replace `model.relation` with sentinel module that raises if called.
- Call `forward(..., fixed_edges=...)`.
- Expect no sentinel error and valid output shape.

**Step 3: Run tests and confirm failure**
- Run: `XDG_CACHE_HOME=.cache mamba run -n diffri python -m unittest tests/test_flowri.py -v`
- Expected: at least one failure due to missing FLOW implementation/fixed-edge logic.

### Task 2: Implement FlowRI objective and sampler (GREEN)

**Files:**
- Modify: `main_model.py`

**Step 1: Add mode switches**
- Add `self.is_flow_mode` and flow hyperparameters (e.g., ODE steps) with safe defaults from config.

**Step 2: Implement flow matching loss**
- Add flow loss path:
  - Sample continuous `t in [0,1]`.
  - Build interpolation `x_t = (1-t)x_0 + tz`.
  - Target velocity `u_t = z - x_0`.
  - Predict velocity with current backbone.
  - Apply loss only on `target_mask`.
- Keep existing regularization behavior (`no-reg` and density term).

**Step 3: Wire forward/validation to flow objective**
- In `forward`, select flow loss when FLOW mode is enabled.
- Add validation version mirroring diffusion's structure.

**Step 4: Implement FLOW sampling with mask consistency**
- Add FLOW branch in `impute`:
  - Initialize from Gaussian noise.
  - Euler integrate from `t=1 -> 0`.
  - After each step, re-project observed entries:
    - `x <- cond_mask*observed_data + target_mask*x`

### Task 3: Implement fixed graph reuse across ODE path (GREEN)

**Files:**
- Modify: `diff_models.py`

**Step 1: Refactor edge inference**
- Extract helper for edge inference from `forward` so graph can be computed once and reused.

**Step 2: Add `fixed_edges` path**
- Support `forward(..., fixed_edges=...)`:
  - Skip relation network call when `fixed_edges` is provided.
  - Preserve output contract (`prediction`, `reg_loss`).

**Step 3: Use fixed graph in FLOW imputation**
- In `main_model.py` FLOW sampler:
  - Infer edges once for each generated sample.
  - Reuse the same `fixed_edges` for all ODE steps.

### Task 4: Update configs for FlowRI defaults

**Files:**
- Modify: `config/kura.yaml`
- Modify: `config/spr.yaml`

**Step 1: Add FlowRI model options**
- Set `model.sampling: FLOW`.
- Add `model.flow_steps` (or equivalent) for ODE integration granularity.

**Step 2: Preserve backward compatibility**
- Ensure missing keys still default to legacy diffusion behavior in code.

### Task 5: Verify behavior (GREEN + verification)

**Files:**
- Existing tests/scripts only

**Step 1: Re-run unit tests**
- Run: `XDG_CACHE_HOME=.cache mamba run -n diffri python -m unittest tests/test_flowri.py -v`
- Expected: all pass.

**Step 2: Run project smoke validation**
- Generate small data if needed:
  - `XDG_CACHE_HOME=.cache mamba run -n diffri python data/kuramoto_gen.py --seed 1 --num-node 5 --density 0.5 --nsample 10`
- Run one-epoch training smoke in FLOW mode to ensure pipeline executes.

**Step 3: Collect evidence**
- Record test outputs and smoke command output in final report.

### Task 6: Commit branch changes

**Files:**
- All modified files above

**Step 1: Review diff**
- `git status --short`
- `git diff -- <files>`

**Step 2: Commit**
- `git add ...`
- `git commit -m "feat: add FlowRI phase1 with flow matching and fixed-graph ODE sampling"`
