"""Deterministic ARC grid semantics; execution is enabled only inside the worker."""

from functools import partial


Grid = tuple[tuple[int, ...], ...]
Program = tuple[int, ...]
Example = tuple[Grid, Grid]
MAX_SIDE = 30
MAX_DEPTH = 5
_CONTAINED = False


def validate_grid(value: object) -> Grid:
    if not isinstance(value, (tuple, list)) or not 1 <= len(value) <= MAX_SIDE:
        raise ValueError("expected 1..30 grid rows")
    width = len(value[0]) if isinstance(value[0], (tuple, list)) else 0
    if not 1 <= width <= MAX_SIDE:
        raise ValueError("expected 1..30 grid columns")
    for row in value:
        if not isinstance(row, (tuple, list)) or len(row) != width:
            raise ValueError("grid must be rectangular")
        if any(type(color) is not int or not 0 <= color <= 9 for color in row):
            raise ValueError("expected integer colors in 0..9")
    return tuple(map(tuple, value))


def validate_program(program: object) -> Program:
    if not isinstance(program, (tuple, list)) or not 1 <= len(program) <= MAX_DEPTH:
        raise ValueError("expected 1..5 expanded primitives")
    if any(type(atom) is not int or not 0 <= atom < len(PRIMITIVES) for atom in program):
        raise ValueError("invalid primitive ID")
    return tuple(program)


def _transpose(grid):
    return tuple(zip(*grid))


def _flip_h(grid):
    return tuple(row[::-1] for row in grid)


def _flip_v(grid):
    return grid[::-1]


def _rotate(grid, turns):
    for _ in range(turns):
        grid = _transpose(_flip_v(grid))
    return grid


def _shift(grid, dy, dx):
    height, width = len(grid), len(grid[0])
    return tuple(tuple(grid[y - dy][x - dx] if 0 <= y - dy < height and 0 <= x - dx < width else 0
                       for x in range(width)) for y in range(height))


def _gravity(grid, vertical, positive):
    lines = _transpose(grid) if vertical else grid
    compacted = []
    for line in lines:
        colors = tuple(c for c in line if c)
        zeros = (0,) * (len(line) - len(colors))
        compacted.append(zeros + colors if positive else colors + zeros)
    result = tuple(compacted)
    return _transpose(result) if vertical else result


def _overlay(grid, flip):
    return tuple(tuple(a or b for a, b in zip(row, other)) for row, other in zip(grid, flip(grid)))


def _bbox(grid, cells):
    if not cells:
        return grid
    ys, xs = zip(*cells)
    return tuple(row[min(xs):max(xs) + 1] for row in grid[min(ys):max(ys) + 1])


def _crop(grid):
    return _bbox(grid, [(y, x) for y, row in enumerate(grid) for x, color in enumerate(row) if color])


def _pad(grid, color):
    if len(grid) + 2 > MAX_SIDE or len(grid[0]) + 2 > MAX_SIDE:
        return None
    border = (color,) * (len(grid[0]) + 2)
    return (border, *((color, *row, color) for row in grid), border)


def _tile(grid, vertical, horizontal):
    if vertical * len(grid) > MAX_SIDE or horizontal * len(grid[0]) > MAX_SIDE:
        return None
    return tuple(row * horizontal for row in grid) * vertical


def _scale(grid):
    if 2 * max(len(grid), len(grid[0])) > MAX_SIDE:
        return None
    rows = (tuple(c for color in row for c in (color, color)) for row in grid)
    return tuple(copy for row in rows for copy in (row, row))


def _neighbors(y, x, height, width):
    if y:
        yield y - 1, x
    if x:
        yield y, x - 1
    if x + 1 < width:
        yield y, x + 1
    if y + 1 < height:
        yield y + 1, x


def _components(grid, *, background=False):
    height, width = len(grid), len(grid[0])
    seen = set()
    for y, row in enumerate(grid):
        for x, color in enumerate(row):
            anchor = (y, x)
            if (color == 0) != background or anchor in seen:
                continue
            pending = [anchor]
            seen.add(anchor)
            component = []
            while pending:
                cell = pending.pop()
                component.append(cell)
                for neighbor in _neighbors(*cell, height, width):
                    yy, xx = neighbor
                    if neighbor not in seen and grid[yy][xx] == color:
                        seen.add(neighbor)
                        pending.append(neighbor)
            yield component


def object_count(grid: Grid) -> int:
    """Count equal-color, nonzero, four-connected objects for grid encoding."""
    return sum(1 for _ in _components(grid))


def _pick(grid, largest):
    sign = -1 if largest else 1
    return min(_components(grid), key=lambda cells: (sign * len(cells), cells[0]), default=())


def _extract(grid, largest):
    return _bbox(grid, _pick(grid, largest))


def _keep(grid, largest):
    cells = set(_pick(grid, largest))
    return tuple(tuple(c if (y, x) in cells else 0 for x, c in enumerate(row))
                 for y, row in enumerate(grid))


def _replace(grid, cells, color):
    if not cells:
        return grid
    result = list(map(list, grid))
    for y, x in cells:
        result[y][x] = color
    return tuple(map(tuple, result))


def _recolor_object(grid, largest, color):
    return _replace(grid, _pick(grid, largest), color)


def _move(grid, dy, dx):
    cells = _pick(grid, True)
    if not cells:
        return grid
    height, width = len(grid), len(grid[0])
    destinations = [(y + dy, x + dx) for y, x in cells]
    if any(not (0 <= y < height and 0 <= x < width) for y, x in destinations):
        return grid
    y, x = cells[0]
    return _replace(_replace(grid, cells, 0), destinations, grid[y][x])


def _fill_holes(grid, color):
    last_y, last_x = len(grid) - 1, len(grid[0]) - 1
    holes = [point for region in _components(grid, background=True)
             if all(0 < y < last_y and 0 < x < last_x for y, x in region) for point in region]
    return _replace(grid, holes, color)


def _outline(grid, color):
    height, width = len(grid), len(grid[0])
    cells = {(y, x) for sy, row in enumerate(grid) for sx, source in enumerate(row) if source
             for y, x in _neighbors(sy, sx, height, width) if grid[y][x] == 0}
    return _replace(grid, cells, color)


def _connect(grid):
    claims = {}
    for vertical, lines in ((False, grid), (True, _transpose(grid))):
        for row, cells in enumerate(lines):
            last = {}
            for column, color in enumerate(cells):
                if not color:
                    continue
                if color in last:
                    for index in range(last[color] + 1, column):
                        if cells[index] == 0:
                            point = (index, row) if vertical else (row, index)
                            claims[point] = min(color, claims.get(point, 10))
                last[color] = column
    return tuple(tuple(claims.get((y, x), c) for x, c in enumerate(row))
                 for y, row in enumerate(grid))


def _map_colors(grid, mapping):
    return tuple(tuple(mapping.get(c, c) for c in row) for row in grid)


def _swap_top2(grid):
    counts = [0] * 10
    for row in grid:
        for color in row:
            counts[color] += 1
    colors = sorted((c for c in range(1, 10) if counts[c]), key=lambda c: (-counts[c], c))
    if len(colors) < 2:
        return grid
    first, second = colors[:2]
    return _map_colors(grid, {first: second, second: first})


def _border(grid, color):
    last_y, last_x = len(grid) - 1, len(grid[0]) - 1
    return tuple(tuple(c if 0 < y < last_y and 0 < x < last_x else color for x, c in enumerate(row))
                 for y, row in enumerate(grid))


def _mask(grid, color):
    return tuple(tuple(c if c == color else 0 for c in row) for row in grid)


def _invert(grid):
    return tuple(tuple(10 - c if c else 0 for c in row) for row in grid)


def _recolor_max(grid, color):
    highest = max(map(max, grid))
    return _map_colors(grid, {highest: color}) if highest else grid


_DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def _colors(name, operation, count, **options):
    return [(f"{name}({c})", partial(operation, color=c, **options)) for c in range(1, count + 1)]


_OPERATIONS = (
    *((f"rot{90 * turns}", partial(_rotate, turns=turns)) for turns in (1, 2, 3)),
    ("flip_h", _flip_h), ("flip_v", _flip_v), ("transpose", _transpose),
    *((f"shift_{name}", partial(_shift, dy=dy, dx=dx)) for name, (dy, dx) in _DIRECTIONS.items()),
    ("gravity_down", partial(_gravity, vertical=True, positive=True)),
    ("gravity_up", partial(_gravity, vertical=True, positive=False)),
    ("gravity_left", partial(_gravity, vertical=False, positive=False)),
    ("gravity_right", partial(_gravity, vertical=False, positive=True)),
    ("mirror_overlay_h", partial(_overlay, flip=_flip_h)),
    ("mirror_overlay_v", partial(_overlay, flip=_flip_v)),
    ("crop_to_nonzero_bbox", _crop), *_colors("pad_border", _pad, 3),
    ("tile_h2", partial(_tile, vertical=1, horizontal=2)),
    ("tile_v2", partial(_tile, vertical=2, horizontal=1)),
    ("tile_2x2", partial(_tile, vertical=2, horizontal=2)), ("scale_2x", _scale),
    ("extract_largest_obj_bbox", partial(_extract, largest=True)),
    ("extract_smallest_obj_bbox", partial(_extract, largest=False)),
    ("keep_largest_obj", partial(_keep, largest=True)),
    ("remove_largest_obj", partial(_recolor_object, largest=True, color=0)),
    ("keep_smallest_obj", partial(_keep, largest=False)),
    *_colors("recolor_largest_obj", _recolor_object, 4, largest=True),
    *_colors("recolor_smallest_obj", _recolor_object, 4, largest=False),
    *((f"move_largest_obj_{name}", partial(_move, dy=dy, dx=dx))
      for name, (dy, dx) in _DIRECTIONS.items()),
    *_colors("fill_enclosed_holes", _fill_holes, 2), *_colors("outline_objects", _outline, 2),
    ("connect_same_color_hv", _connect), ("swap_top2_colors", _swap_top2),
    *_colors("border_fill", _border, 3), *_colors("mask_keep_color", _mask, 3),
    ("invert_nonzero", _invert), *_colors("recolor_max", _recolor_max, 4),
)
PRIMITIVES = tuple(name for name, _ in _OPERATIONS)


def _execute(program: Program, grid: Grid, *, trace=False):
    if not _CONTAINED:
        raise RuntimeError("primitive execution requires the V3 AppContainer")
    states = []
    bounded_noop = False
    executed = 0
    for atom in program:
        result = _OPERATIONS[atom][1](grid)
        executed += 1
        if result is None or not result or not result[0]:
            bounded_noop = True
        else:
            grid = result
        if trace:
            states.append(grid)
    return (tuple(states) if trace else grid), bounded_noop, executed
