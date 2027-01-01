"""write_areas_around_quays.py QUAYS_CSV OUTPUT_GEOJSON: one shape with a square of 6 km around each quay."""
import csv, json, math, sys
from shapely.geometry import box, mapping
from shapely.ops import unary_union

KM = 3
squares = []
for row in csv.DictReader(open(sys.argv[1])):
    lat, lon = float(row["latitude"]), float(row["longitude"])
    dlat = KM / 111.2
    dlon = dlat / max(0.1, math.cos(math.radians(lat)))
    squares.append(box(max(-180, lon - dlon), lat - dlat, min(180, lon + dlon), lat + dlat))
shape = unary_union(squares)
json.dump({"type": "Feature", "properties": {}, "geometry": mapping(shape)}, open(sys.argv[2], "w"))
print(len(squares), "squares,", shape.geom_type, len(getattr(shape, "geoms", [shape])), "parts")
