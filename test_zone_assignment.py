"""
test_zone_assignment.py
------------------------
Basic sanity/unit tests for the zone assignment logic, matching the
"Tests" non-functional requirement from the project brief.

Run with: python -m pytest test_zone_assignment.py -v
"""

import pandas as pd
from main import assign_zone

TEST_ZONES = [
    {"zone_id": 1, "name": "Zone_1", "lat_min": 40.0, "lat_max": 40.2,
     "lon_min": -74.2, "lon_max": -74.0},
    {"zone_id": 2, "name": "Zone_2", "lat_min": 40.2, "lat_max": 40.4,
     "lon_min": -74.4, "lon_max": -74.2},
]


def test_point_assigned_to_correct_zone():
    """A point clearly inside Zone 1's box should get Zone_ID 1."""
    df = pd.DataFrame({"Latitude": [40.1], "Longitude": [-74.1]})
    result = assign_zone(df, TEST_ZONES)
    assert result.loc[0, "Zone_ID"] == 1


def test_point_outside_all_zones_is_unassigned():
    """A point outside every zone's bounds should get Zone_ID -1."""
    df = pd.DataFrame({"Latitude": [41.0], "Longitude": [-75.0]})
    result = assign_zone(df, TEST_ZONES)
    assert result.loc[0, "Zone_ID"] == -1


def test_boundary_point_included_in_lower_bound():
    """A point exactly on a zone's lower boundary should be included
    (assign_zone uses >= for lower bounds)."""
    df = pd.DataFrame({"Latitude": [40.0], "Longitude": [-74.1]})
    result = assign_zone(df, TEST_ZONES)
    assert result.loc[0, "Zone_ID"] == 1


def test_multiple_points_assigned_independently():
    """Vectorized assignment should correctly label each row of a
    multi-row DataFrame independently."""
    df = pd.DataFrame({
        "Latitude": [40.1, 40.3, 41.0],
        "Longitude": [-74.1, -74.3, -75.0],
    })
    result = assign_zone(df, TEST_ZONES)
    assert list(result["Zone_ID"]) == [1, 2, -1]
