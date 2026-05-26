# Implementation Plan: Remove alpha_v/alpha_w from Paper1 Planning

**Goal:** Remove `alpha_v`/`alpha_w` from the planning phase and use 6-DOF Fossen tracking to compute node weights and completion times.

---

## 1. Overview

| Phase | Current | Target |
|-------|---------|--------|
| **Node weights** | Analytical Eq.(3): `t = 2*L/alpha_v + 2*π*n/alpha_w` | 6-DOF tracking completion time per subregion |
| **Completion times** | `simulate_tracking()` (unchanged) | Same |
| **Planning config** | `RegionConfig` has `alpha_v`, `alpha_w` | Remove from config; tracking uses internal defaults |

---

## 2. File-by-File Changes

### 2.1 `config.py`
- Remove `alpha_v` and `alpha_w` from `RegionConfig`.
- Remove `DEFAULT_ALPHA_V`, `DEFAULT_ALPHA_W` (or keep as internal tracking defaults elsewhere).
- Update `get_paper_like_preset()` to drop `alpha_v`/`alpha_w` args and stop passing them into `RegionConfig`.

### 2.2 `graph_builder.py`
- **Remove** `alpha_v`, `alpha_w` from `build_graph()` signature.
- **Replace** analytical node-weight computation (lines 54–74) with tracking-based weights:
  1. For each subregion, generate both horizontal and vertical lawnmower paths via `_subregion_lawnmower_path` (export from `trajectory_generation` or duplicate logic).
  2. Call `simulate_tracking()` on each path (use default `alpha_v`/`alpha_w` inside `tracking6dof`).
  3. Choose strategy with lower completion time; use that time as `omega(v_i)`.
- **Dependency:** `graph_builder` needs access to lawnmower path generation and `simulate_tracking`. Options:
  - Export `subregion_lawnmower_path()` from `trajectory_generation` and import in `graph_builder`.
  - Or move shared path logic to a small helper module.

### 2.3 `tracking6dof.py`
- Make `alpha_v` and `alpha_w` **optional** in `simulate_tracking()` with defaults (e.g. `1.0`, `0.5`).
- Used by both `graph_builder` (node weights) and `metrics` (completion times); callers can omit them.

### 2.4 `trajectory_generation.py`
- Remove `alpha_v` from `generate_trajectories()` signature (currently passed but unused in body).
- Export `subregion_lawnmower_path` (or a public wrapper) for use by `graph_builder`.

### 2.5 `metrics.py`
- Remove `alpha_v`/`alpha_w` from `build_graph()` and `generate_trajectories()` calls.
- Call `simulate_tracking()` without `alpha_v`/`alpha_w` (use defaults), or pass optional tracking params from a separate source if needed later.

### 2.6 `runner.py`
- Remove `--alpha-v` and `--alpha-w` CLI arguments.
- Remove `alpha_v`/`alpha_w` from `results["config"]` and from `get_paper_like_preset()`.

### 2.7 `smoke_tests.py`
- Remove `alpha_v`, `alpha_w` locals.
- Update `build_graph()`, `generate_trajectories()`, and `simulate_tracking()` calls to omit these params.

---

## 3. Staged Follow-Up (Requires User Page Screenshot)

| Item | Description | Blocker |
|------|-------------|---------|
| **II.A** | Align region decomposition / sweep formulation with paper Section II.A | Need user-provided page screenshot for exact notation and constraints |
| **Alg.3** | Align trajectory generation (lawnmower + tree traversal) with paper Algorithm 3 | Need user-provided page screenshot for step-by-step verification |

**Action:** After user provides screenshots of II.A and Alg.3, update `cell_decomposition.py` / `trajectory_generation.py` to match paper notation and flow.

---

## 4. Implementation Order

1. **tracking6dof.py** — Make `alpha_v`/`alpha_w` optional with defaults.
2. **trajectory_generation.py** — Export `subregion_lawnmower_path`; remove `alpha_v` from `generate_trajectories`.
3. **graph_builder.py** — Switch node weights to tracking-based; remove `alpha_v`/`alpha_w`.
4. **config.py** — Remove `alpha_v`/`alpha_w` from `RegionConfig` and `get_paper_like_preset`.
5. **metrics.py** — Update calls to `build_graph`, `generate_trajectories`, `simulate_tracking`.
6. **runner.py** — Remove CLI args and config output.
7. **smoke_tests.py** — Update all calls.

---

## 5. Risk / Notes

- **Performance:** Node-weight computation now runs 2×N tracking simulations (N = number of subregions). Consider caching or coarser `dt` for graph building if needed.
- **Determinism:** `simulate_tracking` with default params should remain deterministic (no disturbance in graph-building phase).

---

## 6. Short Todos List

- [ ] **tracking6dof.py** — Make `alpha_v`/`alpha_w` optional (defaults 1.0, 0.5)
- [ ] **trajectory_generation.py** — Export `subregion_lawnmower_path`; drop `alpha_v` from `generate_trajectories`
- [ ] **graph_builder.py** — Replace analytical node weights with 6-DOF tracking; remove `alpha_v`/`alpha_w`
- [ ] **config.py** — Remove `alpha_v`/`alpha_w` from `RegionConfig` and `get_paper_like_preset`
- [ ] **metrics.py** — Update `build_graph`, `generate_trajectories`, `simulate_tracking` calls
- [ ] **runner.py** — Remove `--alpha-v`/`--alpha-w` CLI and config output
- [ ] **smoke_tests.py** — Remove alpha params from all calls
- [ ] **Follow-up** — II.A and Alg.3 alignment (blocked on user page screenshots)
