import numpy as np

def solve_a79310a0(grid):
    """recolor_cyan_to_red_shift_down: color 8 -> color 2, shape shifts down by 1 row."""
    g = np.array(grid, dtype=int)
    out = np.zeros_like(g)
    out[1:, :] = g[:-1, :]
    out[out == 8] = 2
    return out.tolist()

def solve_54d9e175(grid):
    """fixed_color_remap_fill: split by gray(5) separators into cells, fill each whole cell with mapped color."""
    g = np.array(grid, dtype=int)
    mapping = {2: 7, 3: 8, 1: 6, 4: 9}  # red->orange, green->cyan, blue->magenta, yellow->maroon
    out = g.copy()
    h, w = g.shape
    sep_rows = [r for r in range(h) if set(g[r].tolist()) == {5}]
    sep_cols = [c for c in range(w) if set(g[:, c].tolist()) == {5}]
    row_bounds = [-1] + sep_rows + [h]
    col_bounds = [-1] + sep_cols + [w]
    row_blocks = [(row_bounds[i]+1, row_bounds[i+1]) for i in range(len(row_bounds)-1) if row_bounds[i+1] > row_bounds[i]+1]
    col_blocks = [(col_bounds[i]+1, col_bounds[i+1]) for i in range(len(col_bounds)-1) if col_bounds[i+1] > col_bounds[i]+1]
    for r0, r1 in row_blocks:
        for c0, c1 in col_blocks:
            block = g[r0:r1, c0:c1]
            nonzero = block[block != 0]
            if len(nonzero) == 0:
                continue
            src = int(nonzero[0])
            dst = mapping.get(src, src)
            out[r0:r1, c0:c1] = dst
    return out.tolist()

def solve_9172f3a0(grid):
    """simple_3x_upscale: NxN input -> 3Nx3N output, each pixel -> 3x3 block."""
    g = np.array(grid, dtype=int)
    return np.kron(g, np.ones((3, 3), dtype=int)).tolist()

def solve_d4469b4b(grid):
    """color_to_shape_dictionary: 5x5 single-color input -> fixed 3x3 grey shape by color."""
    g = np.array(grid, dtype=int)
    color = int(np.unique(g[g != 0])[0])
    shapes = {
        1: [[0,5,0],[5,5,5],[0,5,0]],   # blue -> plus
        2: [[5,5,5],[0,5,0],[0,5,0]],   # red -> T
        3: [[0,0,5],[0,0,5],[5,5,5]],   # green -> bottom-right angle
    }
    return shapes[color]

def solve_28bf18c6(grid):
    """crop_and_tile_horizontal: crop to bbox of the shape, tile x2 horizontally."""
    g = np.array(grid, dtype=int)
    ys, xs = np.where(g != 0)
    r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = g[r0:r1+1, c0:c1+1]
    return np.concatenate([crop, crop], axis=1).tolist()

def solve_7953d61e(grid):
    """pinwheel_rotation_tile: NxN -> 2Nx2N, 4 quadrants = 0/90ccw/180/90cw rotations."""
    g = np.array(grid, dtype=int)
    top_right = np.rot90(g, k=1)   # 90 ccw
    bottom_left = np.rot90(g, k=2)  # 180
    bottom_right = np.rot90(g, k=3)  # 90 cw (=270 ccw)
    top = np.concatenate([g, top_right], axis=1)
    bottom = np.concatenate([bottom_left, bottom_right], axis=1)
    return np.concatenate([top, bottom], axis=0).tolist()

def solve_00576224(grid):
    """tiling_geometric: 2x2 input -> 6x6 output. Row-tile parity alternates horizontal flip; each row-tile repeated 3x identically (no column variation)."""
    g = np.array(grid, dtype=int)
    rows = []
    for tr in range(3):
        tile = g[:, ::-1] if tr % 2 == 1 else g.copy()
        rows.append(np.concatenate([tile, tile, tile], axis=1))
    return np.concatenate(rows, axis=0).tolist()

SOLVERS = {
    'a79310a0': solve_a79310a0,
    '54d9e175': solve_54d9e175,
    '9172f3a0': solve_9172f3a0,
    'd4469b4b': solve_d4469b4b,
    '28bf18c6': solve_28bf18c6,
    '7953d61e': solve_7953d61e,
    '00576224': solve_00576224,
}
