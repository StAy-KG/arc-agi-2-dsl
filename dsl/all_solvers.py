"""Combined solver registry for the full ARC-AGI-2 DSL project (tiers 1-5)."""

from dsl.tier1 import SOLVERS as TIER1
from dsl.tier2 import SOLVERS as TIER2
from dsl.tier3 import SOLVERS as TIER3
from dsl.tier4 import SOLVERS as TIER4
from dsl.tier5 import SOLVERS as TIER5

TIER_SOLVERS = {
    1: TIER1,
    2: TIER2,
    3: TIER3,
    4: TIER4,
    5: TIER5,
}

ALL_SOLVERS = {}
for _tier_dict in TIER_SOLVERS.values():
    ALL_SOLVERS.update(_tier_dict)

if __name__ == "__main__":
    from dsl.test_harness import run_all
    print(f"Total solvers loaded: {len(ALL_SOLVERS)}\n")
    run_all(ALL_SOLVERS)
