from textwrap import dedent

import numpy as np
import pytest
import shapely

from ert.config._shapes import CircleShapeConfig, PolygonShapeConfig, ShapeRegistry


def _polygon_from_coords(coords: list[list[tuple[float, float]]]) -> PolygonShapeConfig:
    """Create a PolygonShapeConfig from coordinate lists. No holes are considered."""
    polygons = [shapely.Polygon(ring) for ring in coords]
    multipolygon = shapely.MultiPolygon(polygons)
    return PolygonShapeConfig(wkt=multipolygon.wkt)


def test_that_shape_registry_reuses_identical_circle_shapes():
    shape_registry = ShapeRegistry()
    shape_id_1 = shape_registry.register(
        CircleShapeConfig(east=10.0, north=20.0, radius=2500.0)
    )
    shape_id_2 = shape_registry.register(
        CircleShapeConfig(east=10.0, north=20.0, radius=2500.0)
    )
    assert shape_id_1 == shape_id_2


def test_that_shape_registry_assigns_new_id_for_different_shapes():
    shape_registry = ShapeRegistry()
    shape_id_1 = shape_registry.register(
        CircleShapeConfig(east=10.0, north=20.0, radius=2500.0)
    )
    shape_id_2 = shape_registry.register(
        CircleShapeConfig(east=10.0, north=20.0, radius=3000.0)
    )
    assert shape_id_1 != shape_id_2


def test_that_circle_shape_can_be_relative_or_absolute():
    absolute_shape = CircleShapeConfig(east=10.0, north=20.0, radius=2500.0)
    assert absolute_shape.is_absolute()

    relative_shape = CircleShapeConfig(radius=2500.0)
    assert not relative_shape.is_absolute()

    with pytest.raises(
        ValueError,
        match="Both 'east' and 'north' must be provided, or both must be absent",
    ):
        CircleShapeConfig(east=10.0, radius=2500.0)


def test_that_circle_shape_equality_depends_on_shape_type():
    absolute_shape1 = CircleShapeConfig(east=10.0, north=20.0, radius=2500.0)
    absolute_shape2 = CircleShapeConfig(east=10.0, north=20.0, radius=2500.0)
    absolute_shape3 = CircleShapeConfig(east=10.0, north=21.0, radius=2500.0)
    assert absolute_shape1 == absolute_shape2
    assert absolute_shape1 != absolute_shape3

    relative_shape1 = CircleShapeConfig(radius=2500.0)
    relative_shape2 = CircleShapeConfig(radius=2500.0)
    relative_shape3 = CircleShapeConfig(radius=3000.0)
    assert relative_shape1 == relative_shape2
    assert relative_shape1 != relative_shape3

    assert absolute_shape1 != relative_shape1
    assert relative_shape1 != {"radius": 2500.0}


def test_that_polygon_shape_is_read_from_file(mocked_files):
    mocked_files["polygon.pol"] = dedent(
        """
        0.500000 4.000000 0.000000
        1.000000 7.000000 0.000000
        2.000000 9.000000 0.000000
        3.000000 6.000000 0.000000
        1.000000 5.000000 0.000000
        0.500000 4.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape = PolygonShapeConfig.from_file("polygon.pol")
    expected = [
        [
            (0.5, 4.0),
            (1.0, 7.0),
            (2.0, 9.0),
            (3.0, 6.0),
            (1.0, 5.0),
            (0.5, 4.0),
        ]
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygon_shape_is_normalized(mocked_files):
    mocked_files["polygon.pol"] = dedent(
        """
        2.000000 5.000000 0.000000
        4.000000 6.000000 0.000000
        3.000000 9.000000 0.000000
        1.000000 6.000000 0.000000
        2.000000 5.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape = PolygonShapeConfig.from_file("polygon.pol")
    expected = [
        [
            (1.0, 6.0),
            (3.0, 9.0),
            (4.0, 6.0),
            (2.0, 5.0),
            (1.0, 6.0),
        ]
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygon_shape_is_simplified_within_tolerance(mocked_files):
    mocked_files["polygon.pol"] = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 1.500000 0.000000
        0.000000 2.000000 0.000000
        1.000000 2.200000 0.000000
        2.000000 2.000000 0.000000
        2.050000 1.000000 0.000000
        2.000000 0.000000 0.000000
        1.000000 0.000000 0.000000
        0.000000 0.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape = PolygonShapeConfig.from_file("polygon.pol")
    expected = [
        [
            (0.0, 0.0),
            (0.0, 2.0),
            (1.0, 2.2),
            (2.0, 2.0),
            (2.0, 0.0),
            (0.0, 0.0),
        ]
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygon_shape_keeps_disjoint_polygons(mocked_files):
    mocked_files["polygon.pol"] = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 1.000000 0.000000
        1.000000 1.000000 0.000000
        1.000000 0.000000 0.000000
        0.000000 0.000000 0.000000
        999.000000 999.000000 999.000000

        2.000000 2.000000 0.000000
        2.000000 3.000000 0.000000
        3.000000 3.000000 0.000000
        3.000000 2.000000 0.000000
        2.000000 2.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape = PolygonShapeConfig.from_file("polygon.pol")
    expected = [
        [
            (2.0, 2.0),
            (2.0, 3.0),
            (3.0, 3.0),
            (3.0, 2.0),
            (2.0, 2.0),
        ],
        [
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (1.0, 0.0),
            (0.0, 0.0),
        ],
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygon_shape_merges_overlapping_polygons(mocked_files):
    mocked_files["polygon.pol"] = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 2.000000 0.000000
        2.000000 2.000000 0.000000
        2.000000 0.000000 0.000000
        0.000000 0.000000 0.000000
        999.000000 999.000000 999.000000

        1.000000 1.000000 0.000000
        1.000000 3.000000 0.000000
        3.000000 3.000000 0.000000
        3.000000 1.000000 0.000000
        1.000000 1.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape = PolygonShapeConfig.from_file("polygon.pol")
    expected = [
        [
            (0.0, 0.0),
            (0.0, 2.0),
            (1.0, 2.0),
            (1.0, 3.0),
            (3.0, 3.0),
            (3.0, 1.0),
            (2.0, 1.0),
            (2.0, 0.0),
            (0.0, 0.0),
        ]
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygon_shape_preserves_holes_in_merged_polygon(mocked_files):
    top = dedent(
        """
        0.000000 2.000000 0.000000
        4.000000 2.000000 0.000000
        4.000000 3.000000 0.000000
        0.000000 3.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    bottom = dedent(
        """
        0.000000 0.000000 0.000000
        4.000000 0.000000 0.000000
        4.000000 1.000000 0.000000
        0.000000 1.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    left = dedent(
        """
        0.000000 1.000000 0.000000
        1.000000 1.000000 0.000000
        1.000000 2.000000 0.000000
        0.000000 2.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    right = dedent(
        """
        3.000000 1.000000 0.000000
        4.000000 1.000000 0.000000
        4.000000 2.000000 0.000000
        3.000000 2.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    mocked_files["polygon.pol"] = top + bottom + left + right
    shape = PolygonShapeConfig.from_file("polygon.pol")
    assert shape.contains(np.array([0.5, 1.5]), np.array([0.5, 1.5])).tolist() == [
        True,
        False,
    ]


def test_that_polygon_shape_normalizes_and_simplifies_multipolygons(mocked_files):
    polygon1 = dedent(
        """
        0.000000 0.000000 0.000000
        2.000000 0.000000 0.000000
        2.000000 2.000000 0.000000
        0.000000 2.000000 0.000000
        0.000000 0.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    polygon2 = dedent(
        """
        2.000000 0.000000 0.000000
        4.000000 0.000000 0.000000
        4.000000 2.000000 0.000000
        2.000000 2.000000 0.000000
        2.000000 0.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    polygon3 = dedent(
        """
        4.000000 4.000000 0.000000
        6.000000 4.000000 0.000000
        6.000000 6.000000 0.000000
        4.000000 6.000000 0.000000
        4.000000 4.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    mocked_files["polygon.pol"] = polygon3 + polygon2 + polygon1
    shape = PolygonShapeConfig.from_file("polygon.pol")
    expected = [
        [
            (4.0, 4.0),
            (4.0, 6.0),
            (6.0, 6.0),
            (6.0, 4.0),
            (4.0, 4.0),
        ],
        [
            (0.0, 0.0),
            (0.0, 2.0),
            (4.0, 2.0),
            (4.0, 0.0),
            (0.0, 0.0),
        ],
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygon_shape_raises_when_geometry_is_empty(mocked_files):
    mocked_files["polygon.pol"] = ""
    with pytest.raises(ValueError, match="could not be converted to polygons"):
        PolygonShapeConfig.from_file("polygon.pol")


def test_that_polygon_shape_raises_when_geometry_not_a_polygon(mocked_files):
    mocked_files["polygon.pol"] = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 1.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    with pytest.raises(ValueError, match="Failed to create polygon from file"):
        PolygonShapeConfig.from_file("polygon.pol")


def test_that_polygons_are_equal_within_tolerance(mocked_files):
    mocked_files["polygon1.pol"] = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 1.000000 0.000000
        1.000000 1.000000 0.000000
        1.000000 0.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape1 = PolygonShapeConfig.from_file("polygon1.pol")

    mocked_files["polygon2.pol"] = dedent(
        """
        0.050000 0.050000 0.000000
        0.050000 1.050000 0.000000
        1.050000 1.050000 0.000000
        1.050000 0.050000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape2 = PolygonShapeConfig.from_file("polygon2.pol")

    assert shape1 == shape2


def test_that_self_intersecting_polygon_is_split_into_valid_polygons(mocked_files):
    bowtie_crossing_at_5_5 = dedent(
        """
        0.0 0.0 0.0
        10.0 10.0 0.0
        10.0 0.0 0.0
        0.0 10.0 0.0
        0.0 0.0 0.0
        999.0 999.0 999.0
        """
    )
    separate_square = dedent(
        """
        20.0 0.0 0.0
        20.0 1.0 0.0
        21.0 1.0 0.0
        21.0 0.0 0.0
        20.0 0.0 0.0
        999.0 999.0 999.0
        """
    )

    mocked_files["polygon.pol"] = bowtie_crossing_at_5_5 + separate_square
    shape = PolygonShapeConfig.from_file("polygon.pol")

    expected = [
        [(20.0, 0.0), (20.0, 1.0), (21.0, 1.0), (21.0, 0.0), (20.0, 0.0)],
        [(5.0, 5.0), (10.0, 10.0), (10.0, 0.0), (5.0, 5.0)],
        [(0.0, 0.0), (0.0, 10.0), (5.0, 5.0), (0.0, 0.0)],
    ]
    assert shape == _polygon_from_coords(expected)


def test_that_polygons_are_not_equal_outside_tolerance(mocked_files):
    mocked_files["polygon1.pol"] = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 1.000000 0.000000
        1.000000 1.000000 0.000000
        1.000000 0.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape1 = PolygonShapeConfig.from_file("polygon1.pol")

    mocked_files["polygon2.pol"] = dedent(
        """
        0.150000 0.150000 0.000000
        0.150000 1.150000 0.000000
        1.150000 1.150000 0.000000
        1.150000 0.150000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    shape2 = PolygonShapeConfig.from_file("polygon2.pol")

    assert shape1 != shape2


def test_that_polygons_are_equal_regardless_of_internal_order(mocked_files):
    polygon1 = dedent(
        """
        0.000000 0.000000 0.000000
        0.000000 1.000000 0.000000
        1.000000 1.000000 0.000000
        1.000000 0.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    polygon2 = dedent(
        """
        1.000000 1.000000 0.000000
        1.000000 2.000000 0.000000
        2.000000 2.000000 0.000000
        2.000000 1.000000 0.000000
        999.000000 999.000000 999.000000
        """
    )
    mocked_files["polygon12.pol"] = polygon1 + polygon2
    shape1 = PolygonShapeConfig.from_file("polygon12.pol")

    mocked_files["polygon21.pol"] = polygon2 + polygon1
    shape2 = PolygonShapeConfig.from_file("polygon21.pol")

    assert shape1 == shape2


def test_that_polygons_are_not_equal_to_circles():
    shape1 = PolygonShapeConfig(
        wkt=_polygon_from_coords(
            [[(0.0, 1.0), (1.0, 2.0), (2.0, 1.0), (1.0, 0.0), (0.0, 1.0)]]
        ).wkt
    )
    shape2 = CircleShapeConfig(east=1.0, north=1.0, radius=1.0)

    assert shape1 != shape2


def test_that_polygon_outline_vertices_are_one_closed_ring_per_polygon(mocked_files):
    polygon = dedent(
        """
        0.0 0.0 0.0
        0.0 1.0 0.0
        1.0 1.0 0.0
        1.0 0.0 0.0
        0.0 0.0 0.0
        999.0 999.0 999.0
        2.0 2.0 0.0
        2.0 3.0 0.0
        3.0 3.0 0.0
        3.0 2.0 0.0
        2.0 2.0 0.0
        999.0 999.0 999.0
        """
    )

    mocked_files["disjoint.pol"] = polygon
    shape = PolygonShapeConfig.from_file("disjoint.pol").get_polygon_outline_vertices()

    assert len(shape) == 2
    assert all(outline[0] == outline[-1] for outline in shape)
    assert sorted(sorted(set(outline)) for outline in shape) == [
        [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)],
        [(2.0, 2.0), (2.0, 3.0), (3.0, 2.0), (3.0, 3.0)],
    ]
