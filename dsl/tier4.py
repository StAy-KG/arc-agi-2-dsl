"""Tier 4 solvers for ARC-AGI-2 DSL project."""
import math
import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------------------
# e509e548 - shape topology to color mapping
# ---------------------------------------------------------------------------
def _components(mask, color):
    lbl, n = ndimage.label(mask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    return [list(zip(*np.where(lbl == i))) for i in range(1, n + 1)]


def solve_e509e548(grid):
    g = np.array(grid)
    out = g.copy()
    mask = g != 0
    for cells in _components(mask, None):
        cellset = set(cells)
        degs = {c: sum((c[0]+dr, c[1]+dc) in cellset for dr, dc in
                        [(-1, 0), (1, 0), (0, -1), (0, 1)]) for c in cells}
        endpoints = [c for c, d in degs.items() if d == 1]
        junctions = [c for c, d in degs.items() if d >= 3]
        if junctions:
            color = 2
        elif not endpoints:
            color = 6  # closed loop / cycle, not observed in train but safe default
        else:
            start = endpoints[0]
            path = [start]
            prev, cur = None, start
            while True:
                nbrs = [(cur[0]+dr, cur[1]+dc) for dr, dc in
                         [(-1, 0), (1, 0), (0, -1), (0, 1)]
                         if (cur[0]+dr, cur[1]+dc) in cellset and (cur[0]+dr, cur[1]+dc) != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                path.append(nxt)
                prev, cur = cur, nxt
            turns = 0
            for i in range(1, len(path) - 1):
                d1 = (path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
                d2 = (path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])
                if d1 != d2:
                    turns += 1
            color = 1 if turns == 1 else 6
        for c in cells:
            out[c] = color
    return out.tolist()


# ---------------------------------------------------------------------------
# 57aa92db - template shape transfer (key shape grown at hint locations)
# ---------------------------------------------------------------------------
def solve_57aa92db(grid):
    g = np.array(grid)
    out = g.copy()
    comps = _components(g != 0, None)
    color_sets = [set(g[c] for c in comp) for comp in comps]
    anchor_color = set.intersection(*color_sets).pop()

    parsed = []
    for comp in comps:
        anchor_cells = [c for c in comp if g[c] == anchor_color]
        other_cells = [c for c in comp if g[c] != anchor_color]
        ar0 = min(c[0] for c in anchor_cells)
        ar1 = max(c[0] for c in anchor_cells)
        ac0 = min(c[1] for c in anchor_cells)
        ac1 = max(c[1] for c in anchor_cells)
        block = ar1 - ar0 + 1
        other_color = None
        if other_cells:
            oc = set(g[c] for c in other_cells)
            other_color = oc.pop()
        offsets = set()
        for (r, c) in other_cells:
            br = (r - ar0) // block if r >= ar0 else -((ar0 - r + block - 1) // block)
            bc = (c - ac0) // block if c >= ac0 else -((ac0 - c + block - 1) // block)
            offsets.add((br, bc))
        parsed.append(dict(comp=comp, anchor_tl=(ar0, ac0), block=block,
                            other_color=other_color, offsets=offsets))

    template = max(parsed, key=lambda d: len(d['offsets']))
    for d in parsed:
        if d is template:
            continue
        tl = d['anchor_tl']
        blk = d['block']
        col = d['other_color']
        for (br, bc) in template['offsets']:
            r0 = tl[0] + br * blk
            c0 = tl[1] + bc * blk
            out[r0:r0 + blk, c0:c0 + blk] = col
    return out.tolist()


# ---------------------------------------------------------------------------
# 94414823 - template matching: frame + corner keys -> fill quadrants
# ---------------------------------------------------------------------------
def solve_94414823(grid):
    g = np.array(grid)
    out = g.copy()
    frame_color = 5
    fr, fc = np.where(g == frame_color)
    r0, r1 = fr.min(), fr.max()
    c0, c1 = fc.min(), fc.max()
    cr = (r0 + r1) / 2
    cc = (c0 + c1) / 2
    ir0, ir1 = r0 + 1, r1 - 1
    ic0, ic1 = c0 + 1, c1 - 1
    mid_r = (ir0 + ir1 + 1) // 2
    mid_c = (ic0 + ic1 + 1) // 2

    marker_positions = list(zip(*np.where((g != 0) & (g != frame_color))))
    for (mr, mc) in marker_positions:
        color = g[mr, mc]
        top = mr < cr
        left = mc < cc
        for (qt, ql) in [(top, left), (not top, not left)]:
            rr0, rr1 = (ir0, mid_r - 1) if qt else (mid_r, ir1)
            cc0, cc1 = (ic0, mid_c - 1) if ql else (mid_c, ic1)
            out[rr0:rr1 + 1, cc0:cc1 + 1] = color
    return out.tolist()


# ---------------------------------------------------------------------------
# 538b439f - mirror marker(s) across a divider line, fill gap with line color
# ---------------------------------------------------------------------------
def _find_divider_line(g, bg):
    n_rows, n_cols = g.shape
    for r in range(n_rows):
        vals = set(g[r, :])
        if len(vals) == 1:
            v = list(vals)[0]
            if v != bg:
                return 'h', r, v
    for c in range(n_cols):
        vals = set(g[:, c])
        if len(vals) == 1:
            v = list(vals)[0]
            if v != bg:
                return 'v', c, v
    return None


def solve_538b439f(grid):
    g = np.array(grid)
    out = g.copy()
    bg_color = np.bincount(g.flatten()).argmax()
    axis, pos, line_color = _find_divider_line(g, bg_color)
    other_colors = set(np.unique(g).tolist()) - {bg_color, line_color}

    for color in other_colors:
        mask = (g == color)
        lbl, n = ndimage.label(mask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        comps = []
        has_singleton = False
        for i in range(1, n + 1):
            cells = list(zip(*np.where(lbl == i)))
            if len(cells) == 1:
                has_singleton = True
            comps.append(cells)
        if has_singleton:
            continue  # scatter/noise texture color, not a marker to mirror
        for cells in comps:
            rows = [c[0] for c in cells]
            cols = [c[1] for c in cells]
            r0, r1 = min(rows), max(rows)
            c0, c1 = min(cols), max(cols)
            bbox_area = (r1 - r0 + 1) * (c1 - c0 + 1)
            if len(cells) != bbox_area:
                continue  # not a solid rectangle
            if axis == 'v':
                near_d = pos - c1 - 1
                far_d = pos - c0 - 1
                mirror_c0 = pos + 1 + near_d
                mirror_c1 = pos + 1 + far_d
                out[r0:r1 + 1, mirror_c0:mirror_c1 + 1] = color
                lo_col = min(c0, mirror_c0)
                hi_col = max(c1, mirror_c1)
                for rr in range(r0, r1 + 1):
                    for cc in range(lo_col, hi_col + 1):
                        if cc == pos:
                            continue
                        if (c0 <= cc <= c1) or (mirror_c0 <= cc <= mirror_c1):
                            continue
                        out[rr, cc] = line_color
            else:
                near_d = pos - r1 - 1
                far_d = pos - r0 - 1
                mirror_r0 = pos + 1 + near_d
                mirror_r1 = pos + 1 + far_d
                out[mirror_r0:mirror_r1 + 1, c0:c1 + 1] = color
                lo_row = min(r0, mirror_r0)
                hi_row = max(r1, mirror_r1)
                for cc in range(c0, c1 + 1):
                    for rr in range(lo_row, hi_row + 1):
                        if rr == pos:
                            continue
                        if (r0 <= rr <= r1) or (mirror_r0 <= rr <= mirror_r1):
                            continue
                        out[rr, cc] = line_color
    return out.tolist()


# ---------------------------------------------------------------------------
# 1a2e2828 - stripe z-order: find which stripe color is always on top
# ---------------------------------------------------------------------------
def solve_1a2e2828(grid):
    g = np.array(grid)
    colors = [int(c) for c in np.unique(g) if c != 0]
    bands = {}
    for c in colors:
        rs, cs = np.where(g == c)
        r0, r1 = rs.min(), rs.max()
        c0, c1 = cs.min(), cs.max()
        if (r1 - r0 + 1) < (c1 - c0 + 1):
            bands[c] = ('h', r0, r1)
        else:
            bands[c] = ('v', c0, c1)
    beats = {c: set() for c in colors}
    for c1_ in colors:
        o1, a1, b1 = bands[c1_]
        for c2_ in colors:
            if c1_ == c2_:
                continue
            o2, a2, b2 = bands[c2_]
            if o1 == 'h' and o2 == 'v':
                val = int(g[a1, a2])
                if val == c1_:
                    beats[c1_].add(c2_)
                elif val == c2_:
                    beats[c2_].add(c1_)
    changed = True
    while changed:
        changed = False
        for c in colors:
            new = set(beats[c])
            for o in list(beats[c]):
                new |= beats[o]
            if new != beats[c]:
                beats[c] = new
                changed = True
    winner = None
    for c in colors:
        if len(beats[c]) == len(colors) - 1:
            winner = c
            break
    return [[winner]]


# ---------------------------------------------------------------------------
# 963c33f8 - per-column gravity drop with obstacles. The falling object is a
# multi-column vertical "flag": columns whose bottom cell is the tip/marker
# color act like a Tetris piece and stop on the first gray obstacle below;
# columns without that tip color ignore obstacles entirely and fall straight
# through to the floor.
# ---------------------------------------------------------------------------
def solve_963c33f8(grid):
    g = np.array(grid).copy()
    nrows, ncols = g.shape
    bg = np.bincount(g.flatten()).argmax()
    mask = g != bg
    lbl, n = ndimage.label(mask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    flag_label = None
    for i in range(1, n + 1):
        rows = np.where(lbl == i)[0]
        if 0 in rows:
            flag_label = i
            break
    frs, fcs = np.where(lbl == flag_label)
    fr0, fr1 = frs.min(), frs.max()
    fc0, fc1 = fcs.min(), fcs.max()
    flag_pattern = g[fr0:fr1 + 1, fc0:fc1 + 1].copy()
    flag_h = fr1 - fr0 + 1
    flag_colors_counts = {}
    for v in flag_pattern.flatten():
        if v != bg:
            flag_colors_counts[v] = flag_colors_counts.get(v, 0) + 1
    majority_color = max(flag_colors_counts, key=flag_colors_counts.get)
    tip_color = (list(set(flag_colors_counts) - {majority_color})[0]
                 if len(flag_colors_counts) > 1 else None)
    obstacle_color = list(set(np.unique(g).tolist()) - {bg} - set(flag_colors_counts))[0]

    out = g.copy()
    out[fr0:fr1 + 1, fc0:fc1 + 1] = bg
    for ci in range(fc0, fc1 + 1):
        col_pattern = flag_pattern[:, ci - fc0]
        has_tip = (tip_color is not None) and (col_pattern[-1] == tip_color)
        col = g[:, ci]
        if has_tip:
            obstacle_rows = np.where(col == obstacle_color)[0]
            landing_bottom = obstacle_rows.min() - 1 if len(obstacle_rows) > 0 else nrows - 1
        else:
            landing_bottom = nrows - 1
        start_row = landing_bottom - flag_h + 1
        out[start_row:landing_bottom + 1, ci] = col_pattern
    return out.tolist()


# ---------------------------------------------------------------------------
# 3d6c6e23 - color count -> triangular pyramid stack (per marker column)
# ---------------------------------------------------------------------------
def solve_3d6c6e23(grid):
    g = np.array(grid)
    nrows, ncols = g.shape
    rs, cs = np.where(g != 0)
    out = np.zeros_like(g)
    for anchor_col in sorted(set(cs.tolist())):
        colors_here = [int(c) for c in np.unique(g[:, anchor_col]) if c != 0]
        counts = {c: int((g[:, anchor_col] == c).sum()) for c in colors_here}
        sorted_colors = sorted(colors_here, key=lambda c: counts[c])
        N = sum(counts.values())
        k = round(math.sqrt(N))
        layer_sizes = [2 * i + 1 for i in range(k)]

        idx = 0
        remaining = counts[sorted_colors[0]]
        layer_colors = []
        for size in layer_sizes:
            layer_colors.append(sorted_colors[idx])
            remaining -= size
            if remaining <= 0 and idx < len(sorted_colors) - 1:
                idx += 1
                remaining = counts[sorted_colors[idx]]

        num_layers = len(layer_sizes)
        for i, (size, color) in enumerate(zip(layer_sizes, layer_colors)):
            row = nrows - 1 - (num_layers - 1 - i)
            half = size // 2
            out[row, anchor_col - half:anchor_col + half + 1] = color
    return out.tolist()


# ---------------------------------------------------------------------------
# 1d61978c - majority pixel family recolor (diagonal \ vs / stroke families)
# ---------------------------------------------------------------------------
def solve_1d61978c(grid):
    g = np.array(grid)
    out = g.copy()
    line_color = 5
    mask = g == line_color
    rs, cs = np.where(mask)
    cellset = set(zip(rs.tolist(), cs.tolist()))
    back_cells = set()
    fwd_cells = set()
    for (r, c) in cellset:
        is_back = (r - 1, c - 1) in cellset or (r + 1, c + 1) in cellset
        is_fwd = (r - 1, c + 1) in cellset or (r + 1, c - 1) in cellset
        if is_back:
            back_cells.add((r, c))
        if is_fwd:
            fwd_cells.add((r, c))
    if len(back_cells) >= len(fwd_cells):
        major, minor = back_cells, fwd_cells
    else:
        major, minor = fwd_cells, back_cells
    for (r, c) in major:
        out[r, c] = 8
    for (r, c) in minor:
        out[r, c] = 2
    return out.tolist()


# ---------------------------------------------------------------------------
# 1da012fc - shapes recolored by legend reading order
# ---------------------------------------------------------------------------
def solve_1da012fc(grid):
    g = np.array(grid)
    out = g.copy()
    box_color = 5
    box_mask = g == box_color
    brs, bcs = np.where(box_mask)
    br0, br1 = brs.min(), brs.max()
    bc0, bc1 = bcs.min(), bcs.max()
    keys = []
    for r in range(br0, br1 + 1):
        for c in range(bc0, bc1 + 1):
            v = g[r, c]
            if v != 0 and v != box_color:
                keys.append((r, c, int(v)))
    keys.sort(key=lambda k: (k[0], k[1]))
    key_colors = [k[2] for k in keys]

    all_colors = set(np.unique(g).tolist()) - {0, box_color} - set(key_colors)
    shape_color = list(all_colors)[0]

    shape_mask = g == shape_color
    lbl, n = ndimage.label(shape_mask, structure=np.ones((3, 3)))
    shapes = []
    for i in range(1, n + 1):
        cells = list(zip(*np.where(lbl == i)))
        r0 = min(c[0] for c in cells)
        c0 = min(c[1] for c in cells)
        shapes.append((r0, c0, cells))
    shapes.sort(key=lambda s: (s[0], s[1]))

    for (r0, c0, cells), color in zip(shapes, key_colors):
        for (r, c) in cells:
            out[r, c] = color
    return out.tolist()


# ---------------------------------------------------------------------------
# 776ffc46 - recolor shapes matching a CLOSED bracket-key's sample shape
# (open/L-shaped brackets are decoys and must be ignored)
# ---------------------------------------------------------------------------
def solve_776ffc46(grid):
    g = np.array(grid)
    out = g.copy()
    bracket_color = 5
    target_color = 1

    bmask = g == bracket_color
    lbl, n = ndimage.label(bmask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    active_samples = []
    for i in range(1, n + 1):
        cells = list(zip(*np.where(lbl == i)))
        cellset = set(cells)
        degs = {c: sum((c[0] + dr, c[1] + dc) in cellset for dr, dc in
                        [(-1, 0), (1, 0), (0, -1), (0, 1)]) for c in cells}
        is_closed = all(d == 2 for d in degs.values())
        if not is_closed:
            continue
        r0 = min(c[0] for c in cells)
        r1 = max(c[0] for c in cells)
        c0 = min(c[1] for c in cells)
        c1 = max(c[1] for c in cells)
        sample_cells = []
        sample_color = None
        for r in range(r0 + 1, r1):
            for c in range(c0 + 1, c1):
                v = g[r, c]
                if v != 0 and v != bracket_color:
                    sample_cells.append((r, c))
                    sample_color = int(v)
        if not sample_cells:
            continue
        rr0 = min(c[0] for c in sample_cells)
        cc0 = min(c[1] for c in sample_cells)
        norm = frozenset((r - rr0, c - cc0) for r, c in sample_cells)
        active_samples.append((norm, sample_color))

    tmask = g == target_color
    tlbl, tn = ndimage.label(tmask, structure=np.ones((3, 3)))
    for i in range(1, tn + 1):
        cells = list(zip(*np.where(tlbl == i)))
        r0 = min(c[0] for c in cells)
        c0 = min(c[1] for c in cells)
        norm = frozenset((r - r0, c - c0) for r, c in cells)
        for sample_norm, color in active_samples:
            if norm == sample_norm:
                for (r, c) in cells:
                    out[r, c] = color
                break
    return out.tolist()


# ---------------------------------------------------------------------------
# 351d6448 - extrapolate the next "block" (row-band separated by full lines
# of a fixed color) continuing the trend across the previous blocks. Handles
# both monotonic growth (a shape/region that fills in over time) and
# translation (an object sliding by a constant step each block).
# ---------------------------------------------------------------------------
def solve_351d6448(grid):
    g = np.array(grid)
    nrows, ncols = g.shape
    sep_color = 5
    sep_rows = [r for r in range(nrows) if len(set(g[r, :].tolist())) == 1 and g[r, 0] == sep_color]
    blocks = []
    prev = -1
    for sr in sep_rows + [nrows]:
        blocks.append(g[prev + 1:sr])
        prev = sr
    block_h = blocks[0].shape[0]
    N = len(blocks)

    non_monotonic = False
    for r in range(block_h):
        for c in range(ncols):
            seq = [int(b[r, c]) for b in blocks]
            changes = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
            if changes > 1:
                non_monotonic = True

    if non_monotonic:
        colors = sorted(set(int(v) for b in blocks for v in b.flatten() if v != 0))
        new_block = np.zeros_like(blocks[-1])
        for color in colors:
            starts = []
            rel_offsets = None
            row_of_color = None
            for b in blocks:
                rs, cs = np.where(b == color)
                if len(cs) == 0:
                    starts.append(None)
                    continue
                start = cs.min()
                starts.append(start)
                if rel_offsets is None:
                    row_of_color = rs[0]
                    rel_offsets = sorted((cs - start).tolist())
            valid = [(i, s) for i, s in enumerate(starts) if s is not None]
            idxs = np.array([v[0] for v in valid], dtype=float)
            svals = np.array([v[1] for v in valid], dtype=float)
            A_mat = np.vstack([idxs, np.ones_like(idxs)]).T
            coef, *_ = np.linalg.lstsq(A_mat, svals, rcond=None)
            a, b0 = coef
            new_start = round(a * N + b0)
            for off in rel_offsets:
                new_block[row_of_color, new_start + off] = color
        return new_block.tolist()

    transitions = []
    active_rows = set()
    for r in range(block_h):
        for c in range(ncols):
            seq = [int(b[r, c]) for b in blocks]
            if len(set(seq)) == 1:
                continue
            val_before = seq[0]
            k = next(i for i, v in enumerate(seq) if v != val_before)
            val_after = seq[k]
            transitions.append((r, c, k, val_before, val_after))
            active_rows.add(r)

    new_block = blocks[-1].copy()
    if transitions:
        val_before_common = transitions[0][3]
        val_after_common = transitions[0][4]
        A_mat = np.array([[t[0], t[1], 1] for t in transitions], dtype=float)
        k_vec = np.array([t[2] for t in transitions], dtype=float)
        coef, *_ = np.linalg.lstsq(A_mat, k_vec, rcond=None)
        A, B, C = coef
        for r in active_rows:
            for c in range(ncols):
                cur_val = int(blocks[-1][r, c])
                if cur_val == val_before_common:
                    predicted_k = A * r + B * c + C
                    if N >= round(predicted_k):
                        new_block[r, c] = val_after_common
    return new_block.tolist()


# ---------------------------------------------------------------------------
# df978a02 - champion (largest) shape steals 1 "nose" pixel from each other
# shape (nose = the pixel closest to the grid center, based on which side of
# the grid the shape sits on: a left-side shape's nose is its rightmost
# pixel, a right-side shape's is leftmost, a top shape's is bottommost, a
# bottom shape's is topmost). The champion then grows by that many cells at
# its own outward-facing end (same side-of-grid direction as its own nose
# rule would pick, but extending away from center), choosing the positions
# nearest to its own centroid on the perpendicular axis.
# ---------------------------------------------------------------------------
def _shape_direction(cells, grid_shape):
    cr = sum(c[0] for c in cells) / len(cells)
    cc = sum(c[1] for c in cells) / len(cells)
    center_r = (grid_shape[0] - 1) / 2
    center_c = (grid_shape[1] - 1) / 2
    dr = cr - center_r
    dc = cc - center_c
    if abs(dr) > abs(dc):
        return 'top' if dr < 0 else 'bottom'
    else:
        return 'left' if dc < 0 else 'right'


def _shape_nose(cells, direction):
    if direction == 'left':
        extreme = max(c[1] for c in cells)
        cands = [c for c in cells if c[1] == extreme]
    elif direction == 'right':
        extreme = min(c[1] for c in cells)
        cands = [c for c in cells if c[1] == extreme]
    elif direction == 'top':
        extreme = max(c[0] for c in cells)
        cands = [c for c in cells if c[0] == extreme]
    else:  # bottom
        extreme = min(c[0] for c in cells)
        cands = [c for c in cells if c[0] == extreme]
    if len(cands) == 1:
        return cands[0]
    cr = sum(c[0] for c in cells) / len(cells)
    cc = sum(c[1] for c in cells) / len(cells)
    return min(cands, key=lambda c: (c[0] - cr) ** 2 + (c[1] - cc) ** 2)


def solve_df978a02(grid):
    g = np.array(grid)
    out = g.copy()
    bg = np.bincount(g.flatten()).argmax()
    colors = [int(c) for c in np.unique(g) if c != bg]
    shapes = {}
    for color in colors:
        mask = g == color
        lbl, n = ndimage.label(mask, structure=np.ones((3, 3)))
        cells = list(zip(*np.where(lbl == 1)))
        shapes[color] = cells
    champion_color = max(shapes, key=lambda c: len(shapes[c]))
    donors = [c for c in colors if c != champion_color]

    for dcol in donors:
        cells = shapes[dcol]
        direction = _shape_direction(cells, g.shape)
        nose = _shape_nose(cells, direction)
        out[nose] = bg

    n_donors = len(donors)
    champ_cells = shapes[champion_color]
    r0 = min(c[0] for c in champ_cells)
    r1 = max(c[0] for c in champ_cells)
    c0 = min(c[1] for c in champ_cells)
    c1 = max(c[1] for c in champ_cells)
    cr = sum(c[0] for c in champ_cells) / len(champ_cells)
    cc = sum(c[1] for c in champ_cells) / len(champ_cells)

    direction = _shape_direction(champ_cells, g.shape)

    if direction == 'top':
        new_row = r0 - 1
        candidates = sorted(range(c0, c1 + 1), key=lambda c: abs(c - cc))
        for c in candidates[:n_donors]:
            out[new_row, c] = champion_color
    elif direction == 'bottom':
        new_row = r1 + 1
        candidates = sorted(range(c0, c1 + 1), key=lambda c: abs(c - cc))
        for c in candidates[:n_donors]:
            out[new_row, c] = champion_color
    elif direction == 'left':
        new_col = c0 - 1
        candidates = sorted(range(r0, r1 + 1), key=lambda r: abs(r - cr))
        for r in candidates[:n_donors]:
            out[r, new_col] = champion_color
    elif direction == 'right':
        new_col = c1 + 1
        candidates = sorted(range(r0, r1 + 1), key=lambda r: abs(r - cr))
        for r in candidates[:n_donors]:
            out[r, new_col] = champion_color

    return out.tolist()


# ---------------------------------------------------------------------------
# 7ec998c9 - marker shoots vertical rays to top/bottom edges, each turning
# 90 degrees along the edge; turn direction picks the side with more room
# (shorter ray turns toward the near/short side), tie broken by column
# position relative to center.
# ---------------------------------------------------------------------------
def solve_7ec998c9(grid):
    g = np.array(grid)
    out = g.copy()
    bg = np.bincount(g.flatten()).argmax()
    nrows, ncols = g.shape
    colors = [c for c in np.unique(g) if c != bg]
    marker_color = colors[0]
    mr, mc = [int(x[0]) for x in np.where(g == marker_color)]
    ray_color = 1

    up_dist = mr
    down_dist = nrows - 1 - mr
    center_col = (ncols - 1) / 2

    if up_dist < down_dist:
        up_turn, down_turn = 'left', 'right'
    elif up_dist > down_dist:
        up_turn, down_turn = 'right', 'left'
    else:
        if mc > center_col:
            up_turn, down_turn = 'left', 'right'
        else:
            up_turn, down_turn = 'right', 'left'

    for r in range(0, mr):
        out[r, mc] = ray_color
    if up_turn == 'left':
        for c in range(0, mc):
            out[0, c] = ray_color
    else:
        for c in range(mc + 1, ncols):
            out[0, c] = ray_color

    for r in range(mr + 1, nrows):
        out[r, mc] = ray_color
    if down_turn == 'left':
        for c in range(0, mc):
            out[nrows - 1, c] = ray_color
    else:
        for c in range(mc + 1, ncols):
            out[nrows - 1, c] = ray_color

    return out.tolist()


# ---------------------------------------------------------------------------
# a1aa0c1e - "ladder" rung count -> horizontal bar of that length, one bar
# per zone (each zone bounded by a full-row separator line containing a
# repeating rung pattern). A "9" divider column follows the bars, then a "5"
# marker column: the marker is placed in the row of whichever zone has the
# FEWEST rungs (zones with 0 rungs/no pattern are not eligible); ties are
# broken by picking the zone whose rung-pattern center is spatially nearest
# (2D distance) to the marker's own position.
# ---------------------------------------------------------------------------
def solve_a1aa0c1e(grid):
    g = np.array(grid)
    nrows, ncols = g.shape
    bg = 0
    sep_rows = []
    for r in range(nrows):
        vals = set(g[r, :].tolist())
        if len(vals) == 1 and list(vals)[0] != bg:
            sep_rows.append((r, int(g[r, 0])))
    zones = []
    for i in range(len(sep_rows) - 1):
        r0 = sep_rows[i][0] + 1
        r1 = sep_rows[i + 1][0] - 1
        color = sep_rows[i][1]
        height = r1 - r0 + 1
        rung_count = 0
        rung_rows = []
        for r in range(r0, r1 + 1):
            row = g[r, :]
            cs = np.where(row == color)[0]
            if len(cs) >= 3:
                rung_count += 1
                rung_rows.append(r)
        sub_cs = np.where(g[r0:r1 + 1] == color)[1]
        center_c = (sub_cs.min() + sub_cs.max()) / 2 if len(sub_cs) > 0 else (r0 + r1) / 2
        center_r = sum(rung_rows) / len(rung_rows) if rung_rows else (r0 + r1) / 2
        zones.append(dict(color=color, rungs=rung_count, height=height,
                           center_r=center_r, center_c=center_c))

    max_bar = max(z['height'] // 2 for z in zones)
    width = max_bar + 2
    out = np.zeros((len(zones), width), dtype=int)
    for i, z in enumerate(zones):
        out[i, :z['rungs']] = z['color']
        out[i, max_bar] = 9

    mrs, mcs = np.where(g == 5)
    if len(mrs) > 0:
        mr, mc = int(mrs[0]), int(mcs[0])
        eligible = [(i, z) for i, z in enumerate(zones) if z['rungs'] > 0]
        min_rungs = min(z['rungs'] for i, z in eligible)
        candidates = [(i, z) for i, z in eligible if z['rungs'] == min_rungs]
        if len(candidates) == 1:
            row_idx = candidates[0][0]
        else:
            row_idx = min(candidates, key=lambda iz: (iz[1]['center_r'] - mr) ** 2 +
                          (iz[1]['center_c'] - mc) ** 2)[0]
        out[row_idx, max_bar + 1] = 5

    return out.tolist()


# ---------------------------------------------------------------------------
# b0c4d837 - count empty rows above the fill inside a walled container;
# encode that count as a boustrophedon (snake) fill of a 3x3 grid.
# ---------------------------------------------------------------------------
def solve_b0c4d837(grid):
    g = np.array(grid)
    wall_color = 5
    fill_color = 8
    wr, wc = np.where(g == wall_color)
    r0 = wr.min()
    fr = np.where(g == fill_color)[0]
    fill_top = fr.min()
    n_empty_rows = fill_top - r0

    out = np.zeros((3, 3), dtype=int)
    idx = 0
    for r in range(3):
        cols = range(3) if r % 2 == 0 else range(2, -1, -1)
        for c in cols:
            if idx >= n_empty_rows:
                break
            out[r, c] = fill_color
            idx += 1
        if idx >= n_empty_rows:
            break
    return out.tolist()


# ---------------------------------------------------------------------------
# 505fff84 - extract the strip of cells strictly between a "1" and "8"
# marker in each row (rows without both markers are skipped), stack as rows.
# ---------------------------------------------------------------------------
def solve_505fff84(grid):
    g = np.array(grid)
    out_rows = []
    for r in range(g.shape[0]):
        row = g[r, :]
        ones = np.where(row == 1)[0]
        eights = np.where(row == 8)[0]
        if len(ones) == 0 or len(eights) == 0:
            continue
        c1 = ones[0]
        c8 = eights[0]
        lo, hi = min(c1, c8), max(c1, c8)
        segment = row[lo + 1:hi]
        out_rows.append(segment.tolist())
    return out_rows


# ---------------------------------------------------------------------------
# aab50785 - find pairs of 2x2 "8" blocks sharing the same row range, extract
# the content strictly between each pair's column ranges, stack vertically.
# ---------------------------------------------------------------------------
def solve_aab50785(grid):
    g = np.array(grid)
    mask = g == 8
    lbl, n = ndimage.label(mask, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    blocks = []
    for i in range(1, n + 1):
        cells = list(zip(*np.where(lbl == i)))
        r0 = min(c[0] for c in cells)
        r1 = max(c[0] for c in cells)
        c0 = min(c[1] for c in cells)
        c1 = max(c[1] for c in cells)
        blocks.append((r0, r1, c0, c1))

    used = set()
    pairs = []
    for i in range(len(blocks)):
        if i in used:
            continue
        for j in range(i + 1, len(blocks)):
            if j in used:
                continue
            if blocks[i][0] == blocks[j][0] and blocks[i][1] == blocks[j][1]:
                pairs.append((blocks[i], blocks[j]))
                used.add(i)
                used.add(j)
                break

    pairs.sort(key=lambda p: p[0][0])
    out_rows = []
    for (b1, b2) in pairs:
        r0, r1 = b1[0], b1[1]
        c_lo = min(b1[3], b2[3]) + 1
        c_hi = max(b1[2], b2[2])
        for r in range(r0, r1 + 1):
            out_rows.append(g[r, c_lo:c_hi].tolist())
    return out_rows


# ---------------------------------------------------------------------------
# 5d588b4d - a bar of length N becomes a triangular wave of run-lengths
# 1,2,...,N,...,2,1 separated by single background gaps, laid out in simple
# raster order into a grid as wide as the input.
# ---------------------------------------------------------------------------
def solve_5d588b4d(grid):
    g = np.array(grid)
    nrows, ncols = g.shape
    bg = np.bincount(g.flatten()).argmax()
    colors = [c for c in np.unique(g) if c != bg]
    color = colors[0]
    N = int((g == color).sum())

    seq = []
    for L in list(range(1, N + 1)) + list(range(N - 1, 0, -1)):
        seq += [color] * L
        seq += [bg]
    seq = seq[:-1]

    width = ncols
    height = math.ceil(len(seq) / width)
    out = np.full((height, width), bg, dtype=int)
    idx = 0
    for r in range(height):
        for c in range(width):
            if idx < len(seq):
                out[r, c] = seq[idx]
                idx += 1
    return out.tolist()


SOLVERS = {
    'e509e548': solve_e509e548,
    '57aa92db': solve_57aa92db,
    '94414823': solve_94414823,
    '538b439f': solve_538b439f,
    '1a2e2828': solve_1a2e2828,
    '963c33f8': solve_963c33f8,
    '3d6c6e23': solve_3d6c6e23,
    '1d61978c': solve_1d61978c,
    '1da012fc': solve_1da012fc,
    '776ffc46': solve_776ffc46,
    '351d6448': solve_351d6448,
    'df978a02': solve_df978a02,
    '7ec998c9': solve_7ec998c9,
    'a1aa0c1e': solve_a1aa0c1e,
    'b0c4d837': solve_b0c4d837,
    '505fff84': solve_505fff84,
    'aab50785': solve_aab50785,
    '5d588b4d': solve_5d588b4d,
}
