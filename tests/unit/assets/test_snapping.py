"""Unit tests for asset->H3 snapping kernels.

Pure geometry, fully offline. The load-bearing invariant everywhere is that
returned weights are normalized to sum to 1.0.
"""

from __future__ import annotations

import h3
import pytest
from shapely.geometry import (
    LinearRing,
    LineString,
    MultiLineString,
    Point,
    Polygon,
)

from rsk.assets import snapping


def _weights_sum(pairs):
    return sum(w for _, w in pairs)


class TestSnapPoint:
    def test_single_cell_weight_one(self):
        pairs = snapping.snap_point(41.8, -71.4, 9)
        assert len(pairs) == 1
        cell, weight = pairs[0]
        assert weight == 1.0
        assert cell == h3.latlng_to_cell(41.8, -71.4, 9)


class TestSnapLine:
    def test_weights_normalized(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        coords = [(lon, lat), (lon + 0.02, lat), (lon + 0.04, lat)]
        pairs = snapping.snap_line(coords, 9)
        assert len(pairs) >= 2
        assert _weights_sum(pairs) == pytest.approx(1.0)

    def test_line_within_single_cell(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        # A tiny segment near the centroid stays in one cell.
        pairs = snapping.snap_line([(lon, lat), (lon + 1e-5, lat)], 9)
        assert _weights_sum(pairs) == pytest.approx(1.0)
        assert pairs[0][0] == c

    def test_degenerate_zero_length_line_is_point(self):
        pairs = snapping.snap_line([(-71.4, 41.8), (-71.4, 41.8)], 9)
        assert pairs == [(h3.latlng_to_cell(41.8, -71.4, 9), 1.0)]


class TestSnapPolygon:
    def test_weights_normalized(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        d = 0.02
        ring = [
            (lon - d, lat - d),
            (lon + d, lat - d),
            (lon + d, lat + d),
            (lon - d, lat + d),
            (lon - d, lat - d),
        ]
        pairs = snapping.snap_polygon(ring, 9)
        assert len(pairs) > 1
        assert _weights_sum(pairs) == pytest.approx(1.0)

    def test_small_polygon_within_cell(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        e = 1e-5
        ring = [
            (lon - e, lat - e),
            (lon + e, lat - e),
            (lon + e, lat + e),
            (lon - e, lat + e),
            (lon - e, lat - e),
        ]
        pairs = snapping.snap_polygon(ring, 9)
        assert _weights_sum(pairs) == pytest.approx(1.0)


class TestSnapGeometry:
    def test_point(self):
        pairs = snapping.snap_geometry(Point(-71.4, 41.8), 9)
        assert pairs == [(h3.latlng_to_cell(41.8, -71.4, 9), 1.0)]

    def test_line(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        geom = LineString([(lon, lat), (lon + 0.03, lat)])
        pairs = snapping.snap_geometry(geom, 9)
        assert _weights_sum(pairs) == pytest.approx(1.0)

    def test_polygon(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        d = 0.02
        geom = Polygon(
            [
                (lon - d, lat - d),
                (lon + d, lat - d),
                (lon + d, lat + d),
                (lon - d, lat + d),
            ]
        )
        pairs = snapping.snap_geometry(geom, 9)
        assert _weights_sum(pairs) == pytest.approx(1.0)

    def test_multilinestring_normalized(self):
        c = h3.latlng_to_cell(41.80, -71.40, 9)
        lat, lon = h3.cell_to_latlng(c)
        geom = MultiLineString(
            [
                [(lon, lat), (lon + 0.02, lat)],
                [(lon, lat + 0.02), (lon + 0.02, lat + 0.02)],
            ]
        )
        pairs = snapping.snap_geometry(geom, 9)
        assert _weights_sum(pairs) == pytest.approx(1.0)

    def test_unsupported_geometry_raises(self):
        # LinearRing is a valid shapely geometry but not a snap target.
        ring = LinearRing([(0, 0), (1, 0), (1, 1), (0, 0)])
        with pytest.raises(ValueError):
            snapping.snap_geometry(ring, 9)
