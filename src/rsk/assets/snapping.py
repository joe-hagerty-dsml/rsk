"""Snap point / line / polygon assets onto the canonical H3 grid.

Every asset is reduced to a set of ``(h3_cell, weight)`` pairs whose weights
sum to 1.0, so a downstream weighted join lets the asset inherit a blended
hazard index from the cells it occupies:

- **point**  -> the single containing cell, weight 1.0
- **line**   -> cells along the path, weight = share of line length in each cell
- **polygon**-> cells covering the area, weight = share of polygon area in each cell

Length / area weighting is done in a projected **equal-area metric CRS** (not
in lat/lon degrees, which would distort weights badly away from the equator).
Geometries are stored upstream in EPSG:4326; we project per-call for weighting.

These are pure functions of geometry + resolution, fully unit-testable with
synthetic shapes and no external data.
"""

from __future__ import annotations

import h3
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, base
from shapely.ops import transform as shapely_transform

from rsk.assets.config import DEFAULT_COMPUTATION_CRS

_WGS84 = "EPSG:4326"


def _cell_polygon(cell: str) -> Polygon:
    """Return the hexagon boundary of an H3 cell as a shapely Polygon (lon, lat)."""
    # h3 v4 returns boundary as (lat, lng) tuples.
    boundary = h3.cell_to_boundary(cell)
    return Polygon([(lng, lat) for lat, lng in boundary])


def _projector(src_crs: str, dst_crs: str):
    """Return a callable projecting shapely geometries from src to dst CRS."""
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return lambda geom: shapely_transform(transformer.transform, geom)


def _normalize(pairs: list[tuple[str, float]], min_weight: float) -> list[tuple[str, float]]:
    """Drop tiny weights, then renormalize so the remaining weights sum to 1.0."""
    pairs = [(c, w) for c, w in pairs if w > min_weight]
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return []
    return [(c, w / total) for c, w in pairs]


def snap_point(lat: float, lon: float, resolution: int) -> list[tuple[str, float]]:
    """Snap a point to its single containing H3 cell (weight 1.0)."""
    return [(h3.latlng_to_cell(lat, lon, resolution), 1.0)]


def _candidate_cells_for_line(line: LineString, resolution: int) -> list[str]:
    """Cells the line plausibly crosses: vertex cells joined by H3 grid paths."""
    coords = list(line.coords)
    vertex_cells = [h3.latlng_to_cell(lat, lon, resolution) for lon, lat in coords]
    cells: list[str] = []
    seen: set[str] = set()
    for a, b in zip(vertex_cells, vertex_cells[1:], strict=False):
        try:
            path = h3.grid_path_cells(a, b)
        except Exception:
            # Non-adjacent / pentagon edge cases: fall back to the endpoints.
            path = [a, b]
        for c in path:
            if c not in seen:
                seen.add(c)
                cells.append(c)
    if not cells and vertex_cells:
        cells = [vertex_cells[0]]
    return cells


def snap_line(
    coords: list[tuple[float, float]],
    resolution: int,
    *,
    computation_crs: str = DEFAULT_COMPUTATION_CRS,
    min_weight: float = 1e-4,
) -> list[tuple[str, float]]:
    """Snap a polyline to H3 cells, weighting by line length within each cell.

    Args:
        coords: Vertices as ``(lon, lat)`` in EPSG:4326.
        resolution: Target H3 resolution.
        computation_crs: Equal-area CRS for metric length measurement.
        min_weight: Pairs below this normalized weight are dropped.

    Returns:
        ``(cell, weight)`` pairs whose weights sum to 1.0.
    """
    line = LineString(coords)
    if line.length == 0.0:
        lon, lat = coords[0]
        return snap_point(lat, lon, resolution)

    project = _projector(_WGS84, computation_crs)
    line_m = project(line)
    candidates = _candidate_cells_for_line(line, resolution)

    pairs: list[tuple[str, float]] = []
    for cell in candidates:
        hexagon_m = project(_cell_polygon(cell))
        clipped = line_m.intersection(hexagon_m)
        length = clipped.length
        if length > 0.0:
            pairs.append((cell, length))
    if not pairs:
        # Degenerate: assign whole line to the first candidate cell.
        return [(candidates[0], 1.0)] if candidates else []
    return _normalize(pairs, min_weight)


def _candidate_cells_for_polygon(poly: Polygon, resolution: int) -> list[str]:
    """Cells covering a polygon, including partially-covered boundary cells.

    ``h3.polygon_to_cells`` keeps cells whose *center* falls inside, which
    drops boundary cells. We expand the interior cover by one ring and keep
    any cell whose hexagon actually intersects the polygon.
    """
    lats_lons = [(lat, lon) for lon, lat in poly.exterior.coords]
    holes = [[(lat, lon) for lon, lat in ring.coords] for ring in poly.interiors]
    h3_poly = h3.LatLngPoly(lats_lons, *holes)
    interior = set(h3.polygon_to_cells(h3_poly, resolution))

    if not interior:
        # Polygon smaller than a cell: use the centroid's cell.
        c = poly.centroid
        return [h3.latlng_to_cell(c.y, c.x, resolution)]

    expanded: set[str] = set(interior)
    for cell in interior:
        expanded.update(h3.grid_disk(cell, 1))

    return [c for c in expanded if _cell_polygon(c).intersects(poly)]


def snap_polygon(
    coords: list[tuple[float, float]],
    resolution: int,
    *,
    computation_crs: str = DEFAULT_COMPUTATION_CRS,
    min_weight: float = 1e-4,
) -> list[tuple[str, float]]:
    """Snap a polygon to H3 cells, weighting by polygon area within each cell.

    Args:
        coords: Exterior ring vertices as ``(lon, lat)`` in EPSG:4326.
        resolution: Target H3 resolution.
        computation_crs: Equal-area CRS for metric area measurement.
        min_weight: Pairs below this normalized weight are dropped.

    Returns:
        ``(cell, weight)`` pairs whose weights sum to 1.0.
    """
    poly = Polygon(coords)
    if poly.area == 0.0:
        c = poly.centroid
        return snap_point(c.y, c.x, resolution)

    project = _projector(_WGS84, computation_crs)
    poly_m = project(poly)
    candidates = _candidate_cells_for_polygon(poly, resolution)

    pairs: list[tuple[str, float]] = []
    for cell in candidates:
        hexagon_m = project(_cell_polygon(cell))
        clipped = poly_m.intersection(hexagon_m)
        area = clipped.area
        if area > 0.0:
            pairs.append((cell, area))
    if not pairs:
        c = poly.centroid
        return snap_point(c.y, c.x, resolution)
    return _normalize(pairs, min_weight)


def snap_geometry(
    geom: base.BaseGeometry,
    resolution: int,
    *,
    computation_crs: str = DEFAULT_COMPUTATION_CRS,
    min_weight: float = 1e-4,
) -> list[tuple[str, float]]:
    """Dispatch a shapely geometry (Point/Line/Polygon) to the right snapper.

    Multi-geometries are flattened and their per-part weighted pairs merged
    (proportionally to each part's length/area).
    """
    gtype = geom.geom_type
    if gtype == "Point":
        return snap_point(geom.y, geom.x, resolution)
    if gtype == "LineString":
        return snap_line(
            list(geom.coords),
            resolution,
            computation_crs=computation_crs,
            min_weight=min_weight,
        )
    if gtype == "Polygon":
        return snap_polygon(
            list(geom.exterior.coords),
            resolution,
            computation_crs=computation_crs,
            min_weight=min_weight,
        )
    if gtype.startswith("Multi") or gtype == "GeometryCollection":
        merged: dict[str, float] = {}
        for part in geom.geoms:
            measure = part.length if part.length > 0 else part.area
            if measure <= 0:
                measure = 1.0
            for cell, w in snap_geometry(
                part,
                resolution,
                computation_crs=computation_crs,
                min_weight=0.0,
            ):
                merged[cell] = merged.get(cell, 0.0) + w * measure
        return _normalize(list(merged.items()), min_weight)
    raise ValueError(f"unsupported geometry type: {gtype!r}")
