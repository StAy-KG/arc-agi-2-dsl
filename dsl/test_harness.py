"""Generic ARC test runner. Checks a solver against ALL train+test pairs by exact match."""
import json, os

DATA_DIR = os.environ.get("ARC_DATA", "/home/claude/ARC-AGI-2/data/training")


def _load(task_id):
    with open(os.path.join(DATA_DIR, f"{task_id}.json")) as f:
        return json.load(f)


def test_solver(task_id, func, verbose=True):
    """Run func on every train+test example of task_id. Returns (n_ok, n_total)."""
    d = _load(task_id)
    pairs = [("train", i, ex) for i, ex in enumerate(d["train"])] + \
            [("test", i, ex) for i, ex in enumerate(d["test"])]
    ok = 0
    for split, i, ex in pairs:
        try:
            pred = func(ex["input"])
        except Exception as e:
            if verbose:
                print(f"  {task_id} {split}{i}: EXCEPTION {e}")
            continue
        if pred == ex["output"]:
            ok += 1
        elif verbose:
            print(f"  {task_id} {split}{i}: MISMATCH")
    total = len(pairs)
    if verbose:
        status = "OK" if ok == total else "FAIL"
        print(f"{task_id}: {ok}/{total} [{status}]")
    return ok, total


def run_all(solvers):
    """solvers: dict {task_id: func}. Prints per-task and aggregate stats."""
    tasks_ok = 0
    ex_ok = ex_total = 0
    for tid, fn in solvers.items():
        o, t = test_solver(tid, fn, verbose=True)
        ex_ok += o
        ex_total += t
        if o == t:
            tasks_ok += 1
    print(f"\n=== {tasks_ok}/{len(solvers)} tasks fully solved "
          f"({ex_ok}/{ex_total} examples) ===")
    return tasks_ok, len(solvers)
