import numpy as np
from scipy import ndimage

def solve_9565186b(grid):
    """keep_largest_color_rest_gray: color with largest area stays, all others become gray(5)."""
    g = np.array(grid, dtype=int)
    vals, counts = np.unique(g, return_counts=True)
    biggest = int(vals[np.argmax(counts)])
    out = g.copy()
    mask = (g != biggest)
    out[mask] = 5
    return out.tolist()

def solve_7bb29440(grid):
    """min_marker_count_rect_wins: among blue rectangles, keep the one with fewest interior dot markers."""
    g = np.array(grid, dtype=int)
    mask = g == 1
    lbl, n = ndimage.label(mask, structure=np.ones((3,3)))
    best = None
    for i in range(1, n+1):
        ys, xs = np.where(lbl == i)
        r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()
        sub = g[r0:r1+1, c0:c1+1]
        ndots = int(np.sum((sub != 1) & (sub != 0)))
        if best is None or ndots < best[0]:
            best = (ndots, r0, r1, c0, c1)
    _, r0, r1, c0, c1 = best
    return g[r0:r1+1, c0:c1+1].tolist()

def solve_9d9215db(grid):
    """mirror_corner_cluster_to_border: every point mirrors 4-fold. Single-occurrence colors define
    the 4 corners of a square (via their own mirror). Multi-occurrence colors, whose original points
    lie exactly on the edges of one such square, fill all 4 edges of that square (connector role)."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    ys, xs = np.where(g != 0)
    orig_pts = list(zip(ys.tolist(), xs.tolist()))
    orig_colors = [int(g[y, x]) for y, x in orig_pts]
    color_counts = {c: orig_colors.count(c) for c in set(orig_colors)}

    for y, x in orig_pts:
        color = int(g[y, x])
        out[y, w-1-x] = color
        out[h-1-y, x] = color
        out[h-1-y, w-1-x] = color

    squares = {}
    for color, cnt in color_counts.items():
        if cnt == 1:
            y, x = [p for p in orig_pts if g[p] == color][0]
            my, mx = h-1-y, w-1-x
            r0, r1 = sorted([y, my]); c0, c1 = sorted([x, mx])
            squares[color] = (r0, r1, c0, c1)

    for color, cnt in color_counts.items():
        if cnt < 2:
            continue
        cpts = [p for p in orig_pts if g[p] == color]
        for sq_color, (r0, r1, c0, c1) in squares.items():
            on_edge = all(
                (p[0] in (r0, r1) and c0 <= p[1] <= c1) or (p[1] in (c0, c1) and r0 <= p[0] <= r1)
                for p in cpts
            )
            if not on_edge:
                continue
            for r in (r0, r1):
                for c in range(c0+1, c1):
                    if out[r, c] == 0 and c % 2 == c0 % 2:
                        out[r, c] = color
            for c in (c0, c1):
                for r in range(r0+1, r1):
                    if out[r, c] == 0 and r % 2 == r0 % 2:
                        out[r, c] = color
            break
    return out.tolist()

def solve_c074846d(grid):
    """rotate_bar_90cw_around_pivot_recolor: bar rotates 90cw around gray pivot; old position becomes green."""
    g = np.array(grid, dtype=int)
    out = g.copy()
    py, px = [(int(y), int(x)) for y, x in zip(*np.where(g == 5))][0]
    ys, xs = np.where((g != 0) & (g != 5))
    bar_color = int(g[ys[0], xs[0]])
    cells = list(zip(ys.tolist(), xs.tolist()))
    out[out == bar_color] = 3  # old position -> green
    # rotate each cell 90 cw around pivot: (dr,dc) -> (dc,-dr)
    for (y, x) in cells:
        dr, dc = y - py, x - px
        ndr, ndc = dc, -dr
        out[py+ndr, px+ndc] = bar_color
    out[py, px] = 5
    return out.tolist()

def solve_6ad5bdfd(grid):
    """gravity_toward_marked_wall: whole shapes (connected components) slide as rigid bodies toward the wall."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    wall_side = None
    if np.all(g[0] == 2): wall_side = 'top'
    elif np.all(g[-1] == 2): wall_side = 'bottom'
    elif np.all(g[:,0] == 2): wall_side = 'left'
    elif np.all(g[:,-1] == 2): wall_side = 'right'
    dir_map = {'top': (-1,0), 'bottom': (1,0), 'left': (0,-1), 'right': (0,1)}
    dr, dc = dir_map[wall_side]

    out = np.zeros_like(g)
    if wall_side == 'top': out[0,:] = 2
    elif wall_side == 'bottom': out[-1,:] = 2
    elif wall_side == 'left': out[:,0] = 2
    elif wall_side == 'right': out[:,-1] = 2

    mask = (g != 0) & (g != 2)
    objs = []
    for color in np.unique(g[mask]):
        cmask = g == color
        clbl, cn = ndimage.label(cmask, structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))
        for i in range(1, cn+1):
            ys, xs = np.where(clbl == i)
            objs.append((ys, xs, int(color)))
    # order by distance to wall (closest first)
    def dist_to_wall(o):
        ys, xs = o[0], o[1]
        if wall_side == 'top': return ys.min()
        if wall_side == 'bottom': return h-1-ys.max()
        if wall_side == 'left': return xs.min()
        if wall_side == 'right': return w-1-xs.max()
    objs.sort(key=dist_to_wall)

    for ys, xs, color in objs:
        shift = 0
        while True:
            nys, nxs = ys+dr*(shift+1), xs+dc*(shift+1)
            if nys.min() < 0 or nys.max() >= h or nxs.min() < 0 or nxs.max() >= w:
                break
            if np.any(out[nys, nxs] != 0):
                break
            shift += 1
        out[ys+dr*shift, xs+dc*shift] = color
    return out.tolist()

def solve_f3e62deb(grid):
    """color_coded_direction_slide: shape slides in a fixed direction per its color, until hitting the wall."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    dir_map = {6: (-1,0), 8: (0,1), 4: (1,0), 3: (0,-1)}
    mask = g != 0
    lbl, n = ndimage.label(mask, structure=np.ones((3,3)))
    out = np.zeros_like(g)
    for i in range(1, n+1):
        ys, xs = np.where(lbl == i)
        color = int(g[ys[0], xs[0]])
        dr, dc = dir_map[color]
        # slide until any cell would leave bounds
        shift = 0
        while True:
            nys, nxs = ys+dr*(shift+1), xs+dc*(shift+1)
            if nys.min() < 0 or nys.max() >= h or nxs.min() < 0 or nxs.max() >= w:
                break
            shift += 1
        out[ys+dr*shift, xs+dc*shift] = color
    return out.tolist()

def solve_9c56f360(grid):
    """row_slide_left_onto_cyan_floor: green cell-runs (per row) slide left as rigid segments until hitting cyan."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    out[g == 3] = 0
    for r in range(h):
        row = g[r]
        c = 0
        while c < w:
            if row[c] == 3:
                c0 = c
                while c < w and row[c] == 3:
                    c += 1
                run_len = c - c0
                cyans = np.where(g[r, :c0] == 8)[0]
                start = (cyans.max() + 1) if len(cyans) else 0
                out[r, start:start+run_len] = 3
            else:
                c += 1
    return out.tolist()

def solve_14754a24(grid):
    """complete_plus_with_red: each yellow component that fits inside a plus shape gets its missing
    cells filled red - but only when every missing cell is currently gray(5)."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    lbl, n = ndimage.label(g == 4, structure=np.ones((3,3)))
    for i in range(1, n+1):
        ys, xs = np.where(lbl == i)
        cells = set(zip(ys.tolist(), xs.tolist()))
        best = None
        for cy in range(h):
            for cx in range(w):
                plus = {(cy,cx),(cy-1,cx),(cy+1,cx),(cy,cx-1),(cy,cx+1)}
                inb = {c for c in plus if 0 <= c[0] < h and 0 <= c[1] < w}
                if cells and cells <= inb:
                    miss = inb - cells
                    if miss and all(g[m] == 5 for m in miss):
                        if best is None or len(miss) < len(best):
                            best = miss
        if best:
            for m in best:
                out[m] = 2
    return out.tolist()

def solve_ecdecbb3(grid):
    """connect_dot_to_line_with_socket: each dot connects perpendicular to whichever line
    orientation(s) exist - nearest line on each side it has one - with a red segment + 3x3 socket."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    line_color = 8
    dot_color = 2
    dot_ys, dot_xs = np.where(g == dot_color)
    v_lines = [c for c in range(w) if np.sum(g[:, c] == line_color) > h // 2]
    h_lines = [r for r in range(h) if np.sum(g[r, :] == line_color) > w // 2]

    def add_nest(r, c):
        for rr in range(max(0, r-1), min(h, r+2)):
            for cc in range(max(0, c-1), min(w, c+2)):
                out[rr, cc] = line_color
        out[r, c] = dot_color

    for dy, dx in zip(dot_ys.tolist(), dot_xs.tolist()):
        if v_lines:
            left = [c for c in v_lines if c < dx]
            right = [c for c in v_lines if c > dx]
            if left:
                lc = max(left)
                out[dy, lc+1:dx] = dot_color
                add_nest(dy, lc)
            if right:
                rc = min(right)
                out[dy, dx+1:rc] = dot_color
                add_nest(dy, rc)
        if h_lines:
            up = [r for r in h_lines if r < dy]
            down = [r for r in h_lines if r > dy]
            if up:
                ur = max(up)
                out[ur+1:dy, dx] = dot_color
                add_nest(ur, dx)
            if down:
                dr = min(down)
                out[dy+1:dr, dx] = dot_color
                add_nest(dr, dx)
    return out.tolist()

def solve_97999447(grid):
    """dot_to_dashed_row_rightward: each dot generates a dashed line rightward from its own column."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    ys, xs = np.where(g != 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        color = int(g[y, x])
        for i, c in enumerate(range(x, w)):
            out[y, c] = color if i % 2 == 0 else 5
    return out.tolist()

def solve_21f83797(grid):
    """point_to_gridlines: two markers define a rectangle - draw full row/col lines through them
    in the marker color, and fill the rectangle interior with blue(1)."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = np.zeros_like(g)
    ys, xs = np.where(g != 0)
    color = int(g[ys[0], xs[0]])
    r0, r1 = int(ys.min()), int(ys.max())
    c0, c1 = int(xs.min()), int(xs.max())
    out[r0+1:r1, c0+1:c1] = 1
    out[r0, :] = color
    out[r1, :] = color
    out[:, c0] = color
    out[:, c1] = color
    return out.tolist()

def solve_a57f2f04(grid):
    """pattern_fill_by_marker_color: each colored marker's own bbox forms a tile pattern; the
    matching black rectangle gets fully tiled with it, phase-aligned to the rectangle's own corner."""
    g = np.array(grid, dtype=int)
    bg = 8
    out = g.copy()
    rect_lbl, rn = ndimage.label(g == 0, structure=np.ones((3,3)))
    for ri in range(1, rn+1):
        rys, rxs = np.where(rect_lbl == ri)
        rr0, rr1, rc0, rc1 = int(rys.min()), int(rys.max()), int(rxs.min()), int(rxs.max())
        found_color = None
        for color in np.unique(g):
            if color in (0, bg):
                continue
            mys, mxs = np.where(g == color)
            mr0, mr1, mc0, mc1 = int(mys.min()), int(mys.max()), int(mxs.min()), int(mxs.max())
            # skip if this rectangle piece is just a black gap trapped inside the marker itself
            if mr0 <= rr0 and rr1 <= mr1 and mc0 <= rc0 and rc1 <= mc1:
                continue
            if mr0 <= rr1+1 and mr1 >= rr0-1 and mc0 <= rc1+1 and mc1 >= rc0-1:
                found_color = (color, mr0, mr1, mc0, mc1)
                break
        if found_color is None:
            continue
        color, mr0, mr1, mc0, mc1 = found_color
        th, tw = mr1-mr0+1, mc1-mc0+1
        pattern = (g[mr0:mr1+1, mc0:mc1+1] == color)
        for y in range(rr0, rr1+1):
            for x in range(rc0, rc1+1):
                if pattern[(y-rr0) % th, (x-rc0) % tw]:
                    out[y, x] = color
    return out.tolist()

def solve_d37a1ef5(grid):
    """fill_container_with_gray_bbox_holes: fill the container's interior with the frame color;
    the bbox of the gray dots stays a hole (dots gray, rest of bbox black). Outside untouched."""
    g = np.array(grid, dtype=int)
    out = g.copy()
    ys, xs = np.where(g == 5)
    r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    hole = set(zip(ys.tolist(), xs.tolist()))
    frame_color = None
    fys, fxs = np.where((g != 0) & (g != 5))
    frame_color = int(g[fys[0], fxs[0]])
    fr0, fr1 = int(fys.min()), int(fys.max())
    fc0, fc1 = int(fxs.min()), int(fxs.max())
    for y in range(fr0, fr1+1):
        for x in range(fc0, fc1+1):
            if g[y, x] == 0:
                if r0 <= y <= r1 and c0 <= x <= c1:
                    out[y, x] = 0
                else:
                    out[y, x] = frame_color
    return out.tolist()

def solve_25e02866(grid):
    """overlay_same_size_containers: same-color, same-size containers overlaid onto one canvas."""
    g = np.array(grid, dtype=int)
    bg = int(np.bincount(g.flatten()).argmax())
    # container color = the color forming multiple equal-size square frames (not the background)
    best = None
    for color in np.unique(g):
        if color == bg:
            continue
        lbl, n = ndimage.label(g == color, structure=np.ones((3,3)))
        if n < 2:
            continue
        boxes = []
        for i in range(1, n+1):
            ys, xs = np.where(lbl == i)
            boxes.append((int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())))
        sizes = {(b[1]-b[0], b[3]-b[2]) for b in boxes}
        if len(sizes) == 1:
            best = (color, boxes)
            break
    color, boxes = best
    h = boxes[0][1] - boxes[0][0] + 1
    w = boxes[0][3] - boxes[0][2] + 1
    canvas = np.full((h, w), color)
    for (r0, r1, c0, c1) in boxes:
        sub = g[r0:r1+1, c0:c1+1]
        m = (sub != color) & (sub != bg)
        canvas[m] = sub[m]
    return canvas.tolist()

def solve_0d87d2a6(grid):
    """edge_marker_line_paint_absorb: markers are matched into row/col pairs greedily by LARGEST
    distance first (lines span edge-to-edge). Each drawn line absorbs any rectangle whose bbox
    overlaps it OR is directly adjacent (gap 0) to it."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    ys, xs = np.where(g == 1)
    pts = list(zip(ys.tolist(), xs.tolist()))
    candidates = []
    for i in range(len(pts)):
        for j in range(i+1, len(pts)):
            r1, c1 = pts[i]; r2, c2 = pts[j]
            if r1 == r2:
                candidates.append((abs(c1-c2), i, j, 'row'))
            if c1 == c2:
                candidates.append((abs(r1-r2), i, j, 'col'))
    candidates.sort(reverse=True)
    used = set()
    h_lines, v_lines = set(), set()
    for dist, i, j, kind in candidates:
        if i in used or j in used:
            continue
        used.add(i); used.add(j)
        r1, c1 = pts[i]
        if kind == 'row':
            out[r1, :] = np.where(out[r1, :] == 0, 1, out[r1, :])
            h_lines.add(r1)
        else:
            out[:, c1] = np.where(out[:, c1] == 0, 1, out[:, c1])
            v_lines.add(c1)
    lbl, n = ndimage.label(g == 2, structure=np.ones((3,3)))
    for i in range(1, n+1):
        rys, rxs = np.where(lbl == i)
        r0, r1, c0, c1 = int(rys.min()), int(rys.max()), int(rxs.min()), int(rxs.max())
        touch = any(r0-1 <= lr <= r1+1 for lr in h_lines) or any(c0-1 <= lc <= c1+1 for lc in v_lines)
        if touch:
            out[r0:r1+1, c0:c1+1] = 1
    return out.tolist()

def solve_7b6016b9(grid):
    """enclosed_region_fill: black region reachable from edge -> green; fully enclosed pockets -> red."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    out = g.copy()
    free = g == 0
    reachable = np.zeros_like(free)
    stack = [(0,c) for c in range(w) if free[0,c]] + [(h-1,c) for c in range(w) if free[h-1,c]]
    stack += [(r,0) for r in range(h) if free[r,0]] + [(r,w-1) for r in range(h) if free[r,w-1]]
    seen = set(stack)
    while stack:
        y,x = stack.pop()
        reachable[y,x] = True
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            ny,nx = y+dy,x+dx
            if 0<=ny<h and 0<=nx<w and free[ny,nx] and (ny,nx) not in seen:
                seen.add((ny,nx))
                stack.append((ny,nx))
    out[free & reachable] = 3
    out[free & ~reachable] = 2
    return out.tolist()

def solve_a8c38be5(grid):
    """orientation_sort_border: fragments (gray square + colored nub) sorted into 3x3 border by nub direction."""
    g = np.array(grid, dtype=int)
    lbl, n = ndimage.label(g != 0, structure=np.ones((3,3)))
    raw = []
    for i in range(1, n+1):
        ys, xs = np.where(lbl == i)
        raw.append((int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())))
    # canonical piece size = the most common bbox size (pieces are square)
    sizes = [min(b[1]-b[0]+1, b[3]-b[2]+1) for b in raw]
    size = int(np.bincount(sizes).argmax())
    # split any oversized (merged) bbox into size x size tiles anchored at its top-left
    boxes = []
    for (r0, r1, c0, c1) in raw:
        hh, ww = r1-r0+1, c1-c0+1
        if hh == size and ww == size:
            boxes.append((r0, c0))
        else:
            # merged bbox: slide a size x size window and keep windows whose gray count matches a real piece
            found = []
            for rr in range(r0, r1-size+2):
                for cc in range(c0, c1-size+2):
                    tile = g[rr:rr+size, cc:cc+size]
                    if np.sum(tile != 0) >= size*size - 1 and np.sum(tile == 5) >= 4:
                        found.append((rr, cc, int(np.sum(tile != 0))))
            found.sort(key=lambda t: -t[2])
            chosen = []
            for (rr, cc, _) in found:
                if all(abs(rr-ar) >= size or abs(cc-ac) >= size for ar, ac in chosen):
                    chosen.append((rr, cc))
            boxes.extend(chosen)
    out = np.full((size*3, size*3), 5)
    for (r0, c0) in boxes:
        p = g[r0:r0+size, c0:c0+size]
        nub = np.argwhere((p != 5) & (p != 0))
        if len(nub) == 0:
            continue
        cy = nub[:,0].mean() - (size-1)/2
        cx = nub[:,1].mean() - (size-1)/2
        pr = 0 if cy < -0.1 else (2 if cy > 0.1 else 1)
        pc = 0 if cx < -0.1 else (2 if cx > 0.1 else 1)
        out[pr*size:(pr+1)*size, pc*size:(pc+1)*size] = p
    return out.tolist()

def _ring_cells(cy, cx, r, h, w):
    if r <= 0:
        return {(cy, cx)} if 0 <= cy < h and 0 <= cx < w else set()
    full = {(cy+dy, cx+dx) for dy in range(-r, r+1) for dx in [r-abs(dy), -(r-abs(dy))]}
    return {c for c in full if 0 <= c[0] < h and 0 <= c[1] < w}

def _fit_ring(cells, h, w, allow=6):
    for cy in range(-allow, h+allow):
        for cx in range(-allow, w+allow):
            ds = {abs(y-cy)+abs(x-cx) for y, x in cells}
            if len(ds) == 1:
                r = ds.pop()
                if _ring_cells(cy, cx, r, h, w) == set(cells):
                    return (cy, cx, r)
    return None

def _d753_ring(cy, cx, R):
    return set((cy+dr, cx+dc) for dr in range(-R, R+1) for dc in range(-R, R+1)
               if abs(dr)+abs(dc) == R)

def _d753_clip(s, h, w):
    return set((r, c) for (r, c) in s if 0 <= r < h and 0 <= c < w)

def _d753_recover(cells, h, w):
    """Recover the unique (cy,cx,R) whose (possibly edge-clipped) diamond ring
    equals `cells`. Unique clip-match resolves edge-clipped rings correctly."""
    for cy in range(-h, 2*h):
        for cx in range(-w, 2*w):
            for R in range(0, max(h, w)+2):
                if _d753_clip(_d753_ring(cy, cx, R), h, w) == cells:
                    return (cy, cx, R)
    return None

def solve_d753a70b(grid):
    """diamond_ring_resize: hollow diamond rings (|dr|+|dc|=R) on a solid background.
    grey(5) rings expand R->R+1, red(2) rings shrink R->R-1, centre preserved.
    Rings clipped by the grid edge are resolved via unique clip-match. Static
    markers (other colours) are untouched.
    Known exception: train0 grey bottom shape has only 3 visible pixels (R1) and is
    genuinely ambiguous in its column -> a deliberate 1px shift we disregard."""
    g = np.array(grid, dtype=int)
    h, w = g.shape
    bg = int(np.bincount(g.flatten()).argmax())
    out = g.copy()
    for color, delta in [(5, +1), (2, -1)]:
        lbl, n = ndimage.label(g == color, structure=np.ones((3, 3)))
        for i in range(1, n+1):
            ys, xs = np.where(lbl == i)
            cells = set(zip(ys.tolist(), xs.tolist()))
            rec = _d753_recover(cells, h, w)
            if rec is None:
                continue
            cy, cx, R = rec
            for c in cells:
                out[c] = bg
            for c in _d753_clip(_d753_ring(cy, cx, max(R+delta, 0)), h, w):
                out[c] = color
    return out.tolist()

def solve_2546ccf6(grid):
    """staircase_2x2_tiling_mirror_fill: full-line separators split the grid into a macro-grid
    of blocks; occupied blocks form a diagonal staircase chain. Cover all occupied blocks with
    the minimal set of NON-OVERLAPPING 2x2 macro-squares; each empty block inside a chosen square
    is filled with the mirror (flip across the separating line) of an occupied neighbor block in
    that square. The non-overlap constraint is what leaves the interior 'elbow' gaps empty."""
    g = np.array(grid, dtype=int)
    H, W = g.shape

    sep_rows = [r for r in range(H) if len(set(g[r].tolist())) == 1]
    sep_cols = [c for c in range(W) if len(set(g[:, c].tolist())) == 1]
    rb = [-1] + sep_rows + [H]
    cb = [-1] + sep_cols + [W]
    rspans = [(rb[i]+1, rb[i+1]) for i in range(len(rb)-1) if rb[i+1] > rb[i]+1]
    cspans = [(cb[i]+1, cb[i+1]) for i in range(len(cb)-1) if cb[i+1] > cb[i]+1]
    R, C = len(rspans), len(cspans)

    B = {}
    occ = np.zeros((R, C), int)
    for bi, (r0, r1) in enumerate(rspans):
        for bj, (c0, c1) in enumerate(cspans):
            sub = g[r0:r1, c0:c1]
            B[(bi, bj)] = sub.copy()
            occ[bi, bj] = 1 if (sub != 0).any() else 0

    # greedy minimal non-overlapping 2x2 tiling covering every occupied block
    covered = np.zeros((R, C), int)
    used = np.zeros((R, C), int)
    tiling = []
    for (r, c) in [(r, c) for r in range(R) for c in range(C) if occ[r, c]]:
        if covered[r, c]:
            continue
        best, best_score = None, -1
        for (di, dj) in [(0, 0), (-1, 0), (0, -1), (-1, -1)]:  # (r,c) as any corner
            si, sj = r + di, c + dj
            if not (0 <= si < R-1 and 0 <= sj < C-1):
                continue
            cells = [(si, sj), (si+1, sj), (si, sj+1), (si+1, sj+1)]
            if any(used[x, y] for x, y in cells):
                continue
            score = sum(occ[x, y] and not covered[x, y] for x, y in cells)
            if score > best_score:
                best_score, best = score, (si, sj)
        if best is not None:
            si, sj = best
            for x in range(si, si+2):
                for y in range(sj, sj+2):
                    used[x, y] = 1
                    if occ[x, y]:
                        covered[x, y] = 1
            tiling.append(best)

    out = g.copy()
    for (si, sj) in tiling:
        cells = [(si, sj), (si+1, sj), (si, sj+1), (si+1, sj+1)]
        for (bi, bj) in cells:
            if occ[bi, bj]:
                continue
            for (dbi, dbj, tf) in [(0, -1, np.fliplr), (0, 1, np.fliplr),
                                   (-1, 0, np.flipud), (1, 0, np.flipud)]:
                ni, nj = bi + dbi, bj + dbj
                if (ni, nj) in cells and occ[ni, nj]:
                    r0, r1 = rspans[bi]
                    c0, c1 = cspans[bj]
                    out[r0:r1, c0:c1] = tf(B[(ni, nj)])
                    break
    return out.tolist()

SOLVERS = {
    '9565186b': solve_9565186b,
    '7bb29440': solve_7bb29440,
    '9d9215db': solve_9d9215db,
    'c074846d': solve_c074846d,
    '6ad5bdfd': solve_6ad5bdfd,
    'f3e62deb': solve_f3e62deb,
    '9c56f360': solve_9c56f360,
    '14754a24': solve_14754a24,
    'ecdecbb3': solve_ecdecbb3,
    '97999447': solve_97999447,
    '21f83797': solve_21f83797,
    'a57f2f04': solve_a57f2f04,
    'd37a1ef5': solve_d37a1ef5,
    '25e02866': solve_25e02866,
    '0d87d2a6': solve_0d87d2a6,
    '7b6016b9': solve_7b6016b9,
    'a8c38be5': solve_a8c38be5,
    'd753a70b': solve_d753a70b,
    '2546ccf6': solve_2546ccf6,
}
