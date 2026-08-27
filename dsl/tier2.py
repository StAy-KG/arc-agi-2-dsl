import numpy as np
from scipy import ndimage

def solve_50cb2852(grid):
    """inset_border_cyan_fill: interior of each solid rect (inset 1) filled cyan."""
    g = np.array(grid, dtype=int)
    out = g.copy()
    mask = g != 0
    lbl, n = ndimage.label(mask, structure=np.ones((3,3)))
    for i in range(1, n+1):
        ys, xs = np.where(lbl == i)
        r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()
        if r1 - r0 >= 2 and c1 - c0 >= 2:
            out[r0+1:r1, c0+1:c1] = 8
    return out.tolist()

def solve_bbc9ae5d(grid):
    """staircase_growth: 1-row input, bar length N. Output rows = width//2, row r has length N+r from left edge."""
    g = np.array(grid, dtype=int)
    w = g.shape[1]
    xs = np.where(g[0] != 0)[0]
    color = int(g[0, xs[0]])
    N = len(xs)
    rows = w // 2
    out = np.zeros((rows, w), dtype=int)
    for r in range(rows):
        L = N + r
        out[r, :L] = color
    return out.tolist()

def _point_to_path(grid, path_color):
    """Generic: point colored 2 provides the corner's ROW; the other point provides the corner's COL."""
    g = np.array(grid, dtype=int)
    out = g.copy()
    r2, c2 = [(int(y), int(x)) for y, x in zip(*np.where(g == 2))][0]
    ys, xs = np.where((g != 0) & (g != 2))
    r_other, c_other = int(ys[0]), int(xs[0])
    corner_r, corner_c = r2, c_other
    rr0, rr1 = sorted([r_other, corner_r])
    for r in range(rr0, rr1 + 1):
        if out[r, c_other] == 0:
            out[r, c_other] = path_color
    cc0, cc1 = sorted([c2, corner_c])
    for c in range(cc0, cc1 + 1):
        if out[r2, c] == 0:
            out[r2, c] = path_color
    return out.tolist()

def solve_d4a91cb9(grid):
    return _point_to_path(grid, path_color=4)

def solve_a2fd1cf0(grid):
    return _point_to_path(grid, path_color=8)

def solve_0b17323b(grid):
    """diagonal_extrapolate_red: diagonal of blue dots continues to edge, new dots colored red."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    ys, xs = np.where(g != 0)
    color = int(g[ys[0], xs[0]])
    pts = sorted(zip(ys.tolist(), xs.tolist()))
    (r0,c0),(r1,c1) = pts[0], pts[1]
    dr, dc = r1-r0, c1-c0
    out = g.copy()
    # extend forward from the LAST point
    rlast, clast = pts[-1]
    r, c = rlast+dr, clast+dc
    while 0 <= r < h and 0 <= c < w:
        out[r, c] = 2
        r += dr; c += dc
    # extend backward from the FIRST point
    r, c = r0-dr, c0-dc
    while 0 <= r < h and 0 <= c < w:
        out[r, c] = 2
        r -= dr; c -= dc
    return out.tolist()

def solve_cbded52d(grid):
    """row_marker_copy_left_to_center: 3x3 grid-of-cells, copy left cell's marker into middle cell (same row)."""
    g = np.array(grid, dtype=int)
    out = g.copy()
    h, w = g.shape
    # find black separator rows/cols (gap between blocks)
    sep_rows = [r for r in range(h) if set(g[r].tolist()) == {0}]
    sep_cols = [c for c in range(w) if set(g[:, c].tolist()) == {0}]
    row_bounds = [-1] + sep_rows + [h]
    col_bounds = [-1] + sep_cols + [w]
    row_blocks = [(row_bounds[i]+1, row_bounds[i+1]) for i in range(len(row_bounds)-1) if row_bounds[i+1] > row_bounds[i]+1]
    col_blocks = [(col_bounds[i]+1, col_bounds[i+1]) for i in range(len(col_bounds)-1) if col_bounds[i+1] > col_bounds[i]+1]
    # background color = the single most common color across all blocks
    all_vals = []
    for r0, r1 in row_blocks:
        for c0, c1 in col_blocks:
            all_vals.extend(g[r0:r1, c0:c1].flatten().tolist())
    vals, counts = np.unique(all_vals, return_counts=True)
    bg = int(vals[np.argmax(counts)])
    bh = row_blocks[0][1] - row_blocks[0][0]
    bw = col_blocks[0][1] - col_blocks[0][0]
    # horizontal: for each row-block, if col-block0 and col-block2 agree at a local cell, copy into col-block1
    for r0, r1 in row_blocks:
        b0 = g[r0:r1, col_blocks[0][0]:col_blocks[0][1]]
        b2 = g[r0:r1, col_blocks[2][0]:col_blocks[2][1]]
        for dr in range(bh):
            for dc in range(bw):
                if b0[dr, dc] != bg and b0[dr, dc] == b2[dr, dc]:
                    out[r0+dr, col_blocks[1][0]+dc] = b0[dr, dc]
    # vertical: for each col-block, if row-block0 and row-block2 agree at a local cell, copy into row-block1
    for c0, c1 in col_blocks:
        b0 = g[row_blocks[0][0]:row_blocks[0][1], c0:c1]
        b2 = g[row_blocks[2][0]:row_blocks[2][1], c0:c1]
        for dr in range(bh):
            for dc in range(bw):
                if b0[dr, dc] != bg and b0[dr, dc] == b2[dr, dc]:
                    out[row_blocks[1][0]+dr, c0+dc] = b0[dr, dc]
    return out.tolist()

def solve_0c9aba6e(grid):
    """nor_overlay_halves: divider row splits into 2 halves, output(top half only) = NOR."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    candidates = [r for r in range(h) if len(set(g[r].tolist())) == 1 and g[r,0] != 0]
    div_row = [r for r in candidates if np.sum(g == g[r,0]) == w][0]
    top = g[:div_row] != 0
    bottom = g[div_row+1:] != 0
    out_mask = ~(top | bottom)
    out = np.where(out_mask, 8, 0)
    return out.tolist()

def solve_e133d23d(grid):
    """or_overlay_halves: divider column splits into 2 halves, output = OR, filled red."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    candidates = [c for c in range(w) if len(set(g[:,c].tolist())) == 1 and g[0,c] != 0]
    div_col = [c for c in candidates if np.sum(g == g[0,c]) == h][0]
    left = g[:, :div_col] != 0
    right = g[:, div_col+1:] != 0
    out_mask = left | right
    out = np.where(out_mask, 2, 0)
    return out.tolist()

def solve_c909285e(grid):
    """zoom_crop_marked_region: find small colored-outline marker square, crop to its own bbox directly."""
    g = np.array(grid, dtype=int)
    colors, counts = np.unique(g, return_counts=True)
    candidates = [(c, cnt) for c, cnt in zip(colors, counts) if c != 0]
    candidates.sort(key=lambda x: x[1])
    marker_color = candidates[0][0]
    ys, xs = np.where(g == marker_color)
    r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()
    return g[r0:r1+1, c0:c1+1].tolist()

def solve_d0f5fe59(grid):
    """object_count_to_identity_matrix: count N distinct objects -> NxN identity matrix in object's color."""
    g = np.array(grid, dtype=int)
    mask = g != 0
    lbl, n = ndimage.label(mask, structure=np.ones((3,3)))
    color = int(g[g != 0][0])
    out = np.zeros((n, n), dtype=int)
    for i in range(n):
        out[i, i] = color
    return out.tolist()

def solve_d4b1c2b1(grid):
    """upscale_by_distinct_color_count: scale factor = number of distinct colors in 3x3 input."""
    g = np.array(grid, dtype=int)
    ncolors = len(set(g.flatten().tolist()))
    return np.kron(g, np.ones((ncolors, ncolors), dtype=int)).tolist()

SOLVERS = {
    '50cb2852': solve_50cb2852,
    'bbc9ae5d': solve_bbc9ae5d,
    'd4a91cb9': solve_d4a91cb9,
    'a2fd1cf0': solve_a2fd1cf0,
    '0b17323b': solve_0b17323b,
    'cbded52d': solve_cbded52d,
    '0c9aba6e': solve_0c9aba6e,
    'e133d23d': solve_e133d23d,
    'c909285e': solve_c909285e,
    'd0f5fe59': solve_d0f5fe59,
    'd4b1c2b1': solve_d4b1c2b1,
}
