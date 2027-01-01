#!/usr/bin/env python3
"""The parts of the proof of `world_streets` that no release needs.

    python utils/proof_world_streets.py measure NAME -- COMMAND...
    python utils/proof_world_streets.py hubs FOLDER MERGED
    python utils/proof_world_streets.py page MEASURES RELEASE

- `measure` runs a command, and writes its time, its memory and the disk that it needed to
  `measures/NAME.json`. The own memory of a process leaves out the files that it maps: the
  system can free the memory of a mapped file, so only the own memory must fit in the machine.
- `hubs` compares the connectors of the hubs near the sides of the boxes with those of one build.
  It builds two windows without a border: around Frankfurt, where the boxes 13, 15, 18 and 19
  meet, and from Marseille to Genoa, where the boxes 12, 13, 17 and 18 meet.
- `page` writes the measures and the counts of the network as a page in Markdown.
"""

import itertools
import json
import math
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# (south, west, north, east) of each window. The search of a connector goes 20 km around a hub,
# so the hubs that are compared are at least 25 km inside the window
WINDOWS = ((49.25, 6.75, 51.25, 9.75), (43, 4, 46, 8))
MARGINS = (0.25, 0.4)  # of latitude and of longitude
HUBS = ("port", "airport", "rail_terminal")


def get_own_memory_mib():
    """Return the own memory of the process of this machine that has the most of it."""
    largest = 0
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            lines = path.read_text().splitlines()
        except OSError:  # the process has just ended
            continue
        for line in lines:
            if line.startswith("RssAnon:"):
                largest = max(largest, int(line.split()[1]) / 1024)
    return largest


def measure(name, command):
    free_at_start = lowest = shutil.disk_usage(".").free
    own_memory = 0
    ends = threading.Event()

    def sample():
        nonlocal lowest, own_memory
        while not ends.wait(1):
            lowest = min(lowest, shutil.disk_usage(".").free)
            own_memory = max(own_memory, get_own_memory_mib())

    thread = threading.Thread(target=sample)
    thread.start()
    start = time.time()
    code = subprocess.run(command).returncode
    seconds = time.time() - start
    ends.set()
    thread.join()
    # The largest process of the command. `ru_maxrss` also counts the mapped files
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    Path("measures").mkdir(exist_ok=True)
    row = {
        "name": name,
        "minutes": seconds / 60,
        "peak_mib": peak,
        "own_memory_mib": own_memory,
        "disk_gb": (free_at_start - lowest) / 1e9,
        "free_gb_at_start": free_at_start / 1e9,
        "exit": code,
    }
    Path("measures", f"{name}.json").write_text(json.dumps(row))
    print(row, file=sys.stderr)
    sys.exit(code)


def get_km_to_a_side(point):
    """Return the km from a point to the closest side of its box."""
    from scgraph.pipelines.osm_world_streets import read_boxes

    latitude, longitude = point
    km_per_degree = 111 * math.cos(math.radians(latitude))
    for south, west, north, east in read_boxes().values():
        if south <= latitude < north and west <= longitude < east:
            return min(
                111 * min(latitude - south, north - latitude),
                km_per_degree * min(longitude - west, east - longitude),
            )


def read_connectors(filename, window):
    """Return, for each hub inside the margins of a window, its point and the km of its shortest
    connector of each class, by (node mode, external id)."""
    from scgraph.network_model import network_file

    arrays, header = network_file.read(filename, mapped=True)
    south, west, north, east = window
    south, north = south + MARGINS[0], north - MARGINS[0]
    west, east = west + MARGINS[1], east - MARGINS[1]
    class_names = [row["name"] for row in header["classes"]]
    first_edge_ids, connectors, end = arrays["node_first_edge_ids"], {}, 0
    for node_mode in header["node_modes"]:
        start, end = end, end + node_mode["node_count"]
        if node_mode["name"] not in HUBS:
            continue
        for node_id in range(start, end):
            point = [arrays["node_points"][2 * node_id + i] / 1e7 for i in (0, 1)]
            if not (south <= point[0] <= north and west <= point[1] <= east):
                continue
            km = {}
            for edge_id in range(first_edge_ids[node_id], first_edge_ids[node_id + 1]):
                name = class_names[arrays["edge_class_ids"][edge_id]]
                if name in ("road_connector", "rail_connector"):
                    length = arrays["metric_length"][edge_id]
                    km[name] = min(length, km.get(name, length))
            key = (node_mode["name"], arrays["external_node_ids"][node_id])
            connectors[key] = (point, km)
    return connectors


def build_window(folder, window):
    """Build the network of a window at once, and return its file."""
    from scgraph.pipelines import osm_region_multimodal, osm_world_multimodal
    from scgraph.pipelines import osm_world_streets as streets
    from scgraph.pipelines.network_builder import write_network
    from scgraph.pipelines.steps import step1_hub_tables

    files, sources = streets._get_sources(folder)
    south, west, north, east = window
    # A build leaves out an airport without a flight to another airport of its network. The
    # merged network has the flights of the world. So in this build, each airport of the
    # window with a flight in the world has a flight to each other one
    flying = set().union(*step1_hub_tables.read_flights(files["flights"]))
    airports = [
        hub.id
        for hub in step1_hub_tables.read_airports(files["airports"])
        if hub.id in flying
        and south <= hub.point[0] <= north
        and west <= hub.point[1] <= east
    ]
    files["flights"] = str(folder / "window_flights.csv")
    Path(files["flights"]).write_text(
        "airport_a,airport_b\n"
        + "".join(f"{a},{b}\n" for a, b in itertools.combinations(airports, 2))
    )
    files["osm"] = str(folder / "window.osm.pbf")
    subprocess.run(
        ["osmium", "extract", "--overwrite", "--strategy=complete_ways"]
        + [f"--bbox={west},{south},{east},{north}", f"--output={files['osm']}"]
        + [str(folder / "sources" / "streets.osm.pbf")],
        check=True,
    )
    # The elevations do not change a connector
    network = osm_region_multimodal.build(
        files,
        min_node_count_of_component=osm_world_multimodal.MIN_NODE_COUNT_OF_COMPONENT,
        **{**streets.BUILD_OPTIONS, "add_elevations": False},
    )
    filename = folder / f"window_{south}_{west}.scgraph"
    write_network(network, filename, {"sources": sources})
    return filename


def compare_hubs(folder, merged):
    print("| Hubs | Compared | Other connector | Largest difference in km |")
    print("|---|---|---|---|", flush=True)
    near, far = [], []
    for window in WINDOWS:
        one = read_connectors(build_window(folder, window), window)
        several = read_connectors(merged, window)
        for key in one.keys() | several.keys():
            point = (one.get(key) or several.get(key))[0]
            km = [network.get(key, (None, {}))[1] for network in (one, several)]
            # A connector that one network does not have counts as 20 km, the longest search
            difference = max(
                abs(km[0].get(name, 20) - km[1].get(name, 20))
                for name in ("road_connector", "rail_connector")
            )
            (near if get_km_to_a_side(point) <= 20 else far).append(difference)
            if difference > 0.001:
                print(key, point, *km, file=sys.stderr)
    changed = []
    for name, differences in (("within 20 km of a side", near), ("farther", far)):
        changed.append([d for d in differences if d > 0.001])
        print(
            f"| {name} | {len(differences)} | {len(changed[-1])} "
            f"| {max(changed[-1], default=0):.2f} |"
        )
    # The rule, written in the laboratory page before the run
    if len(near) < 20:
        sys.exit("fewer than 20 hubs near a side: the comparison says nothing")
    if changed[1]:
        sys.exit("a hub far from every side has another connector: a fault of the merge")
    if len(changed[0]) > 0.1 * len(near) or max(changed[0], default=0) > 5:
        sys.exit("too many hubs near a side have another connector, or by too many km")
    print("\nThe rule of the hubs holds.")


def write_page(measures, release):
    print("| Job | Minutes | Memory of the largest process, MiB | Without its mapped files, MiB | Disk used, GB | Free at the start, GB | Exit |")
    print("|---|---|---|---|---|---|---|")
    for path in sorted(Path(measures).glob("*.json")):
        row = json.loads(path.read_text())
        print(
            f"| {row['name']} | {row['minutes']:.1f} | {row['peak_mib']:,.0f} "
            f"| {row['own_memory_mib']:,.0f} "
            f"| {row['disk_gb']:.1f} | {row['free_gb_at_start']:.1f} | {row['exit']} |"
        )
    [network] = json.loads(Path(release, "networks.json").read_text())["networks"]
    print(
        f"\n{network['nodes']:,} nodes, {network['edges']:,} edges, network file of "
        f"{network['bytes'] / 1e9:.2f} GB, zones of {network['compressed_bytes'] / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[4:])
    elif sys.argv[1] == "hubs":
        compare_hubs(Path(sys.argv[2]), sys.argv[3])
    else:
        write_page(*sys.argv[2:])
