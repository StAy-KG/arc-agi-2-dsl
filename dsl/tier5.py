"""Tier 5 solvers for ARC-AGI-2 DSL project (hardest tier)."""
import numpy as np
from scipy import ndimage
from collections import deque, Counter


def _bg_color(g):
    vals, counts = np.unique(g, return_counts=True)
    return vals[np.argmax(counts)]


def _components(g, bg):
    mask = g != bg
    struct8 = np.ones((3, 3), dtype=int)
    lbl, n = ndimage.label(mask, structure=struct8)
    comps = []
    for i in range(1, n + 1):
        rs, cs = np.where(lbl == i)
        cells = [(int(r), int(c), int(g[r, c])) for r, c in zip(rs, cs)]
        comps.append(cells)
    return comps


def solve_d6542281(grid):
    """template_fragment_completion.

    Grid has a background color (mode) plus 1-2 fully-drawn "template"
    shapes (>=4 cells, 8-connected) and several small "fragments"
    (1-3 cells) scattered elsewhere. Each fragment's visible cell(s) match
    a subset of exactly one template's cells at a consistent relative
    offset (translation only, no rotation/reflection); stamping the full
    template at that offset completes the fragment.

    Confirmed on train0, train1, test0, test1 (100% each). One open
    edge-case: in train2, the ORIGINAL (already fully-drawn) template
    instance loses its own corner marker cell (color 3, relative offset
    (3,3) of the 4x4 pattern) in the expected output, while the two newly
    stamped copies gain that same marker cell. No consistent rule for this
    asymmetry (template-self vs. newly-completed-copy) was found; it does
    not reproduce in any other example, so it is left as a known,
    unresolved single-pixel mismatch (83/84 cells correct in that example)
    rather than special-cased/overfit.
    """
    g = np.array(grid)
    R, C = g.shape
    bg = _bg_color(g)
    comps = _components(g, bg)

    TEMPLATE_MIN = 4
    templates = [c for c in comps if len(c) >= TEMPLATE_MIN]
    fragments = [c for c in comps if len(c) < TEMPLATE_MIN]

    out = g.copy()

    for frag in fragments:
        best = None
        for tmpl in templates:
            tmin_r = min(r for r, c, col in tmpl)
            tmin_c = min(c for r, c, col in tmpl)
            trel = {(r - tmin_r, c - tmin_c): col for r, c, col in tmpl}
            for fr, fc, fcol in frag:
                for (dr, dc), tcol in trel.items():
                    if tcol != fcol:
                        continue
                    origin_r, origin_c = fr - dr, fc - dc
                    ok = True
                    for fr2, fc2, fcol2 in frag:
                        rel = (fr2 - origin_r, fc2 - origin_c)
                        if trel.get(rel) != fcol2:
                            ok = False
                            break
                    if ok:
                        best = (trel, origin_r, origin_c)
                        break
                if best:
                    break
            if best:
                break
        if best:
            trel, origin_r, origin_c = best
            for (dr, dc), tcol in trel.items():
                rr, cc = origin_r + dr, origin_c + dc
                if 0 <= rr < R and 0 <= cc < C:
                    out[rr, cc] = tcol

    return out.tolist()


def solve_1190bc91(grid):
    """tower_wall_diagonal_raycast.

    Grid contains one "tower" (a straight line of >=3 cells, each a distinct
    color) and one or two "walls" (2-cell same-color dominoes) elsewhere.

    - The 2 tower cells at the end nearest to a wall (by Euclidean distance
      from any wall cell to either tower end) are the "basis": they emit
      diagonal rays in all 4 directions (NE/NW/SE/SW), drawn LAST so they
      have absolute priority over everything else.
    - The remaining ("secondary") tower cells emit rays in only the 2
      diagonal directions pointing away from the basis end, drawn first.
    - Each wall then flood-fills (4-connected) through the still-background
      (0) cells reachable from its own domino, stopping at any already
      colored cell or the grid edge -- i.e. it fills the whole background
      "pocket" adjacent to it, not just a straight line.

    Confirmed 4/4 on all train+test examples (0 discrepancies).
    """
    g = np.array(grid)
    R, C = g.shape
    mask = g != 0
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    lbl, n = ndimage.label(mask, structure=struct4)
    comps = [list(zip(*np.where(lbl == i))) for i in range(1, n + 1)]

    tower_cells = None
    walls = []
    for cells in comps:
        if len(cells) >= 3:
            tower_cells = cells
        elif len(cells) == 2:
            walls.append(cells)

    rows = sorted(set(r for r, c in tower_cells))
    if len(rows) == 1:
        orientation = 'H'
        tower_sorted = sorted(tower_cells, key=lambda rc: rc[1])
    else:
        orientation = 'V'
        tower_sorted = sorted(tower_cells, key=lambda rc: rc[0])

    endA, endB = tower_sorted[0], tower_sorted[-1]
    all_wall_cells = [cell for w in walls for cell in w]

    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    minA = min((dist(w, endA) for w in all_wall_cells), default=float('inf'))
    minB = min((dist(w, endB) for w in all_wall_cells), default=float('inf'))
    basis_at_A = minA <= minB

    if basis_at_A:
        basis, secondary = tower_sorted[:2], tower_sorted[2:]
    else:
        basis, secondary = tower_sorted[-2:], tower_sorted[:-2]

    out = g.copy()

    def draw_ray(r0, c0, dr, dc, color):
        r, c = r0 + dr, c0 + dc
        while 0 <= r < R and 0 <= c < C:
            out[r, c] = color
            r += dr; c += dc

    if orientation == 'H':
        dirs_secondary = [(-1, 1), (1, 1)] if basis_at_A else [(-1, -1), (1, -1)]
    else:
        dirs_secondary = [(1, 1), (1, -1)] if basis_at_A else [(-1, 1), (-1, -1)]

    for (r, c) in secondary:
        color = g[r, c]
        for dr, dc in dirs_secondary:
            draw_ray(r, c, dr, dc, color)

    dirs_full = [(-1, 1), (-1, -1), (1, 1), (1, -1)]
    for (r, c) in basis:
        color = g[r, c]
        for dr, dc in dirs_full:
            draw_ray(r, c, dr, dc, color)

    for wcells in walls:
        color = g[wcells[0][0], wcells[0][1]]
        q = deque(wcells)
        seen = set(wcells)
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in seen and out[nr, nc] == 0:
                    seen.add((nr, nc))
                    out[nr, nc] = color
                    q.append((nr, nc))

    return out.tolist()


CANVAS = 26
MARGIN = 2
GAP = 2


def solve_33067df9(grid):
    """hidden_grid_projection_expand_merge.

    Input is a small "hidden grid": alternating separator rows/cols (all
    background) and content rows/cols (each cell a color or background).
    Project onto a fixed 26x26 canvas with margin=2 and gap=2 between
    cells; cell_size = (22 - (N-1)*2) // N per axis (N = number of content
    rows/cols on that axis). Horizontally/vertically adjacent hidden cells
    of the SAME color merge into one bigger rectangle (filling the gap
    pixels between them) -- but only where the merge stays a perfect
    rectangle: a vertical merge between two rows is only allowed when both
    rows' horizontal run at that color has the identical column span;
    otherwise each stays a separate block. Confirmed 5/5 (all train+test).
    """
    g = np.array(grid)
    R, C = g.shape
    row_is_bg = [np.all(g[r, :] == 0) for r in range(R)]
    col_is_bg = [np.all(g[:, c] == 0) for c in range(C)]
    content_rows = [i for i, b in enumerate(row_is_bg) if not b]
    content_cols = [i for i, b in enumerate(col_is_bg) if not b]
    N_r, N_c = len(content_rows), len(content_cols)

    hidden = np.array([[g[r, c] for c in content_cols] for r in content_rows])

    cell_r = (22 - (N_r - 1) * GAP) // N_r
    cell_c = (22 - (N_c - 1) * GAP) // N_c

    def pos_r(i):
        s = MARGIN + i * (cell_r + GAP)
        return s, s + cell_r

    def pos_c(j):
        s = MARGIN + j * (cell_c + GAP)
        return s, s + cell_c

    row_runs = []
    for i in range(N_r):
        runs = []
        j = 0
        while j < N_c:
            color = hidden[i, j]
            if color == 0:
                j += 1
                continue
            j2 = j
            while j2 + 1 < N_c and hidden[i, j2 + 1] == color:
                j2 += 1
            runs.append([color, j, j2])
            j = j2 + 1
        row_runs.append(runs)

    used = [[False] * len(row_runs[i]) for i in range(N_r)]
    rects = []
    for i in range(N_r):
        for k, (color, c0, c1) in enumerate(row_runs[i]):
            if used[i][k]:
                continue
            r1 = i
            used[i][k] = True
            ii = i + 1
            while ii < N_r:
                found = None
                for k2, (color2, c0b, c1b) in enumerate(row_runs[ii]):
                    if not used[ii][k2] and color2 == color and c0b == c0 and c1b == c1:
                        found = k2
                        break
                if found is None:
                    break
                used[ii][found] = True
                r1 = ii
                ii += 1
            rects.append((i, r1, c0, c1, color))

    out = np.zeros((CANVAS, CANVAS), dtype=int)
    for (r0, r1, c0, c1, color) in rects:
        pr0, _ = pos_r(r0)
        _, pr1 = pos_r(r1)
        pc0, _ = pos_c(c0)
        _, pc1 = pos_c(c1)
        out[pr0:pr1, pc0:pc1] = color

    return out.tolist()


def solve_15696249(grid):
    """uniform_line_tile_placement.

    Input is always 3x3, output always 9x9 (a 3x3 grid of 3x3 blocks).
    Exactly one row OR one column of the input is uniform (all 3 cells the
    same color). If it's row r, the whole 3x3 input tiles 3x horizontally
    into row-band r of the output (rows r*3:(r+1)*3), all other bands
    stay 0. If it's column c, the input tiles 3x vertically into
    column-band c (cols c*3:(c+1)*3), all other bands stay 0.
    Confirmed 5/5 (all train+test).
    """
    g = np.array(grid)
    out = np.zeros((9, 9), dtype=int)
    uniform_row = None
    for r in range(3):
        if len(set(g[r, :])) == 1:
            uniform_row = r
            break
    if uniform_row is not None:
        r0 = uniform_row * 3
        for k in range(3):
            out[r0:r0+3, k*3:(k+1)*3] = g
        return out.tolist()
    uniform_col = None
    for c in range(3):
        if len(set(g[:, c])) == 1:
            uniform_col = c
            break
    if uniform_col is not None:
        c0 = uniform_col * 3
        for k in range(3):
            out[k*3:(k+1)*3, c0:c0+3] = g
    return out.tolist()


SOLVERS = {
    "1190bc91": solve_1190bc91,
    "d6542281": solve_d6542281,
    "33067df9": solve_33067df9,
    "15696249": solve_15696249,
}
