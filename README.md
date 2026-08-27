# ARC-AGI-2 DSL — Manual Rule Discovery & Solver Suite

A hand-built solver suite for 59 tasks from the [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) benchmark
(Kaggle's [ARC Prize 2026](https://arcprize.org)), built as a disciplined reasoning exercise: for every task,
the exact transformation rule was derived empirically from pixel-level data — never guessed — then implemented,
verified against every train/test example, and only committed once it reached exact-match on all of them.

**Result: 56/59 tasks fully solved (94.9%), 265/269 individual train+test examples passing (98.5%).**

| Tier | Tasks | Fully solved | Examples | Passing |
|---|---|---|---|---|
| 1 — trivial | 7  | 7/7   | 34  | 34/34 |
| 2 — simple | 11 | 11/11 | 52  | 52/52 |
| 3 — moderate | 19 | 18/19 | 83  | 82/83 |
| 4 — complex | 18 | 17/18 | 81  | 79/81 |
| 5 — hardest | 4  | 3/4   | 19  | 18/19 |
| **Total** | **59** | **56/59** | **269** | **265/269** |

Tasks were sorted into 5 tiers by *degrees of freedom* of their rule (how much ambiguity/inference the rule
requires), and coded bottom-up — trivial pattern-matching first, multi-phase composite simulations last.

---

## Why this exists

I'm a data scientist based in Bishkek, Kyrgyzstan, using the ARC Prize as a structured way to build and
demonstrate hands-on reasoning/DL portfolio work while closing a gap in applied PyTorch experience. ARC-AGI-2
is a good fit for this: each task is small, fully inspectable, and forces you to state a precise, falsifiable
rule rather than pattern-match your way to a plausible-looking answer.

## Methodology

1. **Label first.** Every task was manually inspected and assigned a precise verbal rule description
   (`analysis/arc_task_labels_draft.csv`) before any code was written.
2. **Sort by complexity.** Rules were ranked by "degrees of freedom" — how many independent choices the rule
   requires — into 5 tiers (`analysis/complexity_sorted.csv`).
3. **Verify empirically, never eyeball.** Every hypothesis about a rule was checked against raw `numpy` pixel
   diffs across *all* train+test examples before being trusted. When a solver failed, the fix always came from
   `dump → diff → (if unclear) render with the ARC palette`, never from re-guessing.
4. **100% or documented, never overfit.** A solver is only committed once it's exact-match on every example.
   If a task turned out to be genuinely ambiguous from the given examples, it was left with a **documented,
   honest edge-case** rather than special-cased to force a pass (see below).

Common bugs worth naming, since they cost real time:
- `scipy.ndimage.label` with 8-connectivity merges diagonally-touching objects of *different* colors —
  fixed by labeling per-color, not on the full nonzero mask.
- `matplotlib` visually stretches even a 3×3 grid to fill its subplot — always check `.shape` in code, never
  judge grid size by eye.

## Repository layout

```
dsl/
├── tier1.py … tier5.py   # one solve_TASKID(grid) -> list[list[int]] per task, plus a SOLVERS dict
├── all_solvers.py        # ALL_SOLVERS (59 entries) + TIER_SOLVERS (per-tier), combined registry
└── test_harness.py       # test_solver(), run_all() — exact-match runner against ARC-AGI-2 JSON
analysis/
├── complexity_sorted.csv       # tasks grouped into tiers 1-5 by rule complexity
└── arc_task_labels_draft.csv   # per-task verbal rule descriptions
docs/
├── FINAL_REPORT.md       # full write-up incl. open questions
└── images/               # rendered examples used below
```

### Running it

```python
from dsl.all_solvers import ALL_SOLVERS, TIER_SOLVERS
from dsl.test_harness import run_all

run_all(ALL_SOLVERS)          # all 59 tasks
run_all(TIER_SOLVERS[3])      # just tier 3
```

Each solver is a pure function: `solve_TASKID(grid: list[list[int]]) -> list[list[int]]`.

---

## Case studies

### 1. Tier 1 — direct primitive (`9172f3a0`)

The simplest class of rule: a fixed geometric transform with no inference required. Here, an N×N grid
upscales 3× via a Kronecker product — one line of code once the rule is known.

![9172f3a0 example](docs/images/9172f3a0_tier1.png)

```python
def solve_9172f3a0(grid):
    g = np.array(grid, dtype=int)
    return np.kron(g, np.ones((3, 3), dtype=int)).tolist()
```

### 2. Tier 3 — a rule that only works globally (`2546ccf6`)

This one is the best illustration of *why* empirical verification matters. The surface pattern looks local:
a macro-grid of blocks separated by red lines, where some empty blocks get filled with a mirrored copy of a
neighboring occupied block. The obvious hypothesis — "fill any empty block whose 3 neighbors in a 2×2 are
occupied" — fails, because two structurally identical candidate blocks in the same input are treated
differently (one gets filled, one doesn't).

![2546ccf6 example](docs/images/2546ccf6_tier3.png)

Pixel-level comparison of the two "identical-looking" candidates' 3×3 occupancy neighborhoods showed they
were in fact **indistinguishable locally** — proving the true rule had to be global. The actual rule:
the output is the **minimal set of non-overlapping 2×2 macro-squares that covers every occupied block**;
only blocks that land inside a *chosen* square get mirror-filled. This is the kind of rule you cannot find
by staring at one example — it required building an occupancy table across all examples and testing the
covering hypothesis in code.

### 3. Tier 5 — multi-phase composite rule (`1190bc91`)

The hardest tier requires composing several sub-rules with an explicit priority order: a multi-colored
"tower" emits diagonal rays (with a two-tier priority — the tower-end nearest a wall draws *last*, so it
wins collisions), then each "wall" flood-fills the background pocket adjacent to it. Getting this right
required first trying (and rejecting, via a wrong-by-first-example test) the more obvious hypothesis that
walls grow as straight lines rather than flood-filling their pocket.

![1190bc91 example](docs/images/1190bc91_tier5.png)

### 4. Known, documented edge-case — not overfit (`d753a70b`)

An example of the discipline this project tries to enforce: when a rule is genuinely ambiguous given the
data, it gets **documented and left alone** rather than hacked to force a pass on one example.

![d753a70b edge case](docs/images/d753a70b_tier3_edgecase.png)

The confirmed rule — gray hollow diamond rings expand by 1, red ones contract by 1, center preserved —
works on every example except one shape in `train0` that is clipped by the grid edge down to only 3 visible
pixels at radius 1. With that few points, the ring's true column is **mathematically underdetermined** from
the visible evidence; forcing a specific answer here would mean guessing, not solving. The solver documents
this explicitly in its docstring rather than silently special-casing the one input.

---

## Limitations — read this before judging by leaderboard score

**These 56 solvers will not score points on unseen Kaggle ARC-AGI-2 evaluation tasks**, and that's expected,
not a bug. Each `solve_TASKID` encodes a rule discovered for *that specific task_id* in the training set —
there is no generalization mechanism, no shared program search, no primitive library that composes at test
time. A new, unseen task_id gets nothing from this code as written.

What this project *does* demonstrate: the ability to take a genuinely under-specified visual reasoning
problem, extract a precise and falsifiable rule from a handful of examples, verify it rigorously rather than
pattern-match, and know the difference between "solved" and "guessed." That's a distinct (and, for a
portfolio, arguably more useful) skill from writing a generalizing solver — but it is a different skill, and
a real competitive Kaggle submission needs the latter: test-time program synthesis over a shared DSL of
primitives, search, or a model-in-the-loop approach that can compose *new* combinations of these same
primitive ideas (mirroring, flood-fill, ray-casting, macro-grid tiling, gravity, etc.) for tasks it has never
seen. That generalization step is the natural next phase of this project.

Three tasks in the training set itself are also left with **documented, unresolved edge-cases** rather than
forced fixes — see `docs/FINAL_REPORT.md` for the full technical detail on each.
