"""isolated_ferry_ends.py NETWORK_FILE OUTPUT_CSV: the ferries that arrive on an isolated piece of road.

An end of a ferry is isolated when no road leads from it farther than 2 km away (the ferries and the connectors do not
count). For such an end, the script finds the closest node, within 2 km, from which a road leads farther than 2 km."""
import csv, math, sys, time
import numpy as np
from scgraph.network_model import network_file

NEAR_KM, started = 2.0, time.time()
arrays, metadata = network_file.read(sys.argv[1], mapped=True)
classes = metadata["classes"]
first, to = (np.frombuffer(arrays[n], dtype=np.int32) for n in ("node_first_edge_ids", "edge_destination_node_ids"))
edge_class = np.frombuffer(arrays["edge_class_ids"], dtype=np.uint8)
access = np.frombuffer(arrays["edge_travel_profile_access"], dtype=np.uint8)
points = np.frombuffer(arrays["node_points"], dtype=np.int32).reshape(-1, 2)
outside = np.frombuffer(arrays["external_node_ids"], dtype=np.int64)
road_count = next(r["node_count"] for r in metadata["node_modes"] if r["name"] == "road")
is_water = np.array([r["name"] in ("ferry", "shuttle_train") for r in classes])
is_road = [r["edge_mode"] == "road" and r["name"] not in ("ferry", "shuttle_train", "road_connector") for r in classes]
ferries = np.concatenate([s + np.flatnonzero(is_water[edge_class[s:s + 50_000_000]]) for s in range(0, len(to), 50_000_000)])
starts = np.searchsorted(first, ferries, side="right") - 1
after = {}
for a, b, bits in zip(starts.tolist(), to[ferries].tolist(), access[ferries].tolist()): after.setdefault(a, []).append((b, bits))
trips = {}
for a in after:
    if outside[a] < 0: continue
    for b, bits in after[a]:
        seen = {a}  # step over the points at sea (negative ids) that cut an edge in two
        while outside[b] < 0:
            seen.add(b); ahead = [c for c, _ in after.get(b, []) if c not in seen]
            if not ahead: break
            b = ahead[0]
        if outside[b] >= 0 and a != b: trips[min(a, b), max(a, b)] = trips.get((min(a, b), max(a, b)), 0) | bits
ends = sorted({n for t in trips for n in t if n < road_count})
print(f"{road_count:,} road nodes, {len(trips):,} ferries, {len(ends):,} ends, {time.time() - started:.0f} s", flush=True)

def km_between(a, b):
    (la, lo), (lb, lp) = points[a].tolist(), points[b].tolist()
    return 1.112e-5 * math.hypot(la - lb, (lo - lp) * math.cos(math.radians(la / 1e7)))

def explore(node, center):
    """The nodes that roads lead to from `node` within 2 km of `center`, and whether a road leads farther."""
    seen, visit = {node}, [node]
    while visit:
        v = visit.pop()
        for w in [int(to[e]) for e in range(first[v], first[v + 1]) if is_road[edge_class[e]]] + before.get(v, []):
            if w not in seen:
                if km_between(center, w) > NEAR_KM: return seen, True
                seen.add(w); visit.append(w)
    return seen, False

before = {}  # the nodes from which a road arrives at a node, filled below for the nodes near an end
isolated = {n: group for n in ends for group, leaves in [explore(n, n)] if not leaves}
print(f"{len(isolated):,} isolated ends, {time.time() - started:.0f} s", flush=True)
CELL = 200_000
def cells(p): return (p[:, 0] // CELL).astype(np.int64) * 100_000 + p[:, 1] // CELL
ids = np.array(sorted(isolated)); around = np.unique(np.concatenate([cells(points[ids] + np.array([a, b], dtype=np.int64) * CELL) for a in (-1, 0, 1) for b in range(-4, 5)]))
near = np.concatenate([s + np.flatnonzero(np.isin(cells(points[s:min(s + 10_000_000, road_count)]), around)) for s in range(0, road_count, 10_000_000)])
near = near[np.argsort(points[near, 0], kind="stable")]; latitudes = points[near, 0]
# A one-way road can arrive at an end where no road starts: explore again, with the roads in both directions
is_near = np.zeros(len(points), dtype=bool); is_near[near] = True
road_class = np.array(is_road)
for s in range(0, len(to), 50_000_000):
    edges = s + np.flatnonzero(is_near[to[s:s + 50_000_000]] & road_class[edge_class[s:s + 50_000_000]])
    for a, b in zip((np.searchsorted(first, edges, side="right") - 1).tolist(), to[edges].tolist()): before.setdefault(b, []).append(a)
isolated = {n: group for n in isolated for group, leaves in [explore(n, n)] if not leaves}
print(f"{len(isolated):,} isolated ends with the roads in both directions, {time.time() - started:.0f} s", flush=True)
choice = {}
for n, group in isolated.items():
    lat, lon = points[n].tolist()
    lo, hi = np.searchsorted(latitudes, [lat - 181_000, lat + 181_000]); ring = near[lo:hi]
    d = 1.112e-5 * np.hypot(points[ring, 0] - float(lat), (points[ring, 1] - float(lon)) * math.cos(math.radians(lat / 1e7)))
    tried = set(group)
    for i in np.argsort(d):
        if d[i] > NEAR_KM: break
        if int(ring[i]) in tried: continue
        g, leaves = explore(int(ring[i]), n)
        if leaves: choice[n] = float(d[i]); break
        tried |= g
with open(sys.argv[2], "w", newline="") as file:
    out = csv.writer(file); out.writerow(["latitude", "longitude", "osm_node", "nodes", "km_to_road", "other_latitude", "other_longitude", "ferry_km", "access"])
    for (a, b), bits in sorted(trips.items()):
        for n, other in ((a, b), (b, a)):
            if n in isolated: out.writerow([*(points[n] / 1e7), outside[n], len(isolated[n]), round(choice[n], 3) if n in choice else "", *(points[other] / 1e7), round(km_between(n, other), 1), bits])
rows = list(csv.DictReader(open(sys.argv[2])))
def count(rows): return f"{len(rows):,} ferries' ends, {len({r['osm_node'] for r in rows}):,} places"
beside = [r for r in rows if r["km_to_road"]]
print("isolated:", count(rows)); print("with a road that leads away within 2 km:", count(beside))
print("of these, a ferry longer than 4 km:", count([r for r in beside if float(r["ferry_km"]) > 4]), "; open to a car:", count([r for r in beside if float(r["ferry_km"]) > 4 and int(r["access"]) & 1]))
# With the correction, the ferry of an isolated quay also joins a node near it from which a road leads farther
partners = {}
for a, b in trips: partners.setdefault(a, set()).add(b); partners.setdefault(b, set()).add(a)
joined = {n for n in choice for other in partners[n] if km_between(n, other) > 4 for m in partners[other] - {n} if m not in isolated and km_between(n, m) <= NEAR_KM}
print(f"of these, joined to the town too: {len(joined)} places")
print(f"{time.time() - started:.0f} s")
