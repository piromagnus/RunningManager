"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for GPX parser.
"""

from __future__ import annotations

from utils.gpx_parser import parse_gpx_to_timeseries


def test_parse_gpx_without_timestamps():
    """Test parsing route-only GPX without timestamps."""
    points = []
    for i in range(150):
        lat = 45.0 + i * 0.01
        lon = 5.0 + i * 0.01
        ele = 100 + i * 0.5
        points.append(f'<trkpt lat="{lat}" lon="{lon}"><ele>{ele}</ele></trkpt>')

    gpx_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
  <trk>
    <trkseg>
      {"".join(points)}
    </trkseg>
  </trk>
</gpx>"""

    result = parse_gpx_to_timeseries(gpx_content.encode())
    assert not result.empty
    # Timestamp column should not exist for route-only GPX
    assert "timestamp" not in result.columns or result["timestamp"].isna().all()
