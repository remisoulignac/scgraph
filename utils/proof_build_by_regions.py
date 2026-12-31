"""Prove the build by regions: build three regions apart, merge them, and compare with one build.

    python utils/proof_build_by_regions.py sources FOLDER
    python utils/proof_build_by_regions.py region FOLDER --region europe/denmark
    python utils/proof_build_by_regions.py merge FOLDER
    python utils/proof_build_by_regions.py one FOLDER
    python utils/proof_build_by_regions.py compare FOLDER

The workflow `.github/workflows/proof_build_by_regions.yml` runs each command in a job. FOLDER holds
`sources/`, `regions/`, `merged.scgraph` and `one.scgraph`. `--set small` takes two small regions, for a
trial on a computer.

Each step prints a line `STEP {json}` with its seconds, its private memory (before, peak, after) and the
free disk (before, lowest, after). A line `SAMPLE` each minute gives the state of a step that runs: a job
that is stopped leaves these lines. The rules of the proof were written before the run. The lines
`WORLD` apply their rules of three.
"""

import argparse
import ctypes
import gc
import json
import logging
import os
import random
import shutil
import sys
import threading
import time
import types
from array import array
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from scgraph import Graph
from scgraph.geometry.distances import haversine
from scgraph.infrastructure import files as downloads
from scgraph.network_assembly import region_merging
from scgraph.network_assembly.assembly import FIRST_BORDER_NODE_ID
from scgraph.network_model import network_file
from scgraph.network_model.node_modes import build_node_mode_ids
from scgraph.pipelines import (
    network_builder,
    osm_region_multimodal,
    region_files,
)
from scgraph.pipelines.steps.step1_osm_sources import merge_extracts
from scgraph.search.components import (
    build_graph_of_flagged_edges,
    find_strongly_connected_components,
)
from scgraph.sources.osm import ALL_ROADS, BIKE_AND_FOOT_WAYS, FERRIES
from scgraph.sources.osm.region_cut import read_region_polygon
from scgraph.utils import has_cpp

DATE = "261230"  # of the extracts: every job reads the same day
# The regions of each set, and the links between them: (latitude, longitude) of both ends
SETS = {
    "nordic": (
        [
            "europe/denmark",
            "europe/germany/schleswig-holstein",
            "europe/sweden",
        ],
        {
            "Copenhagen-Malmo, bridge": ((55.676, 12.568), (55.605, 13.000)),
            "Helsingor-Helsingborg, ferry": (
                (56.035, 12.610),
                (56.046, 12.694),
            ),
            "Rodby-Puttgarden, ferry": ((54.655, 11.350), (54.500, 11.220)),
            "Frederikshavn-Goteborg, ferry": (
                (57.440, 10.537),
                (57.707, 11.967),
            ),
            "Grenaa-Halmstad, ferry": ((56.413, 10.880), (56.674, 12.857)),
            "Kiel-Goteborg, ferry": ((54.323, 10.133), (57.707, 11.967)),
            "Travemunde-Trelleborg, ferry": (
                (53.960, 10.880),
                (55.376, 13.157),
            ),
            "Ronne-Ystad, ferry": ((55.100, 14.700), (55.430, 13.820)),
            "Flensburg-Aabenraa, land": ((54.780, 9.430), (55.040, 9.420)),
        },
    ),
    "small": (
        ["europe/luxembourg", "europe/germany/saarland"],
        {
            "Schengen-Perl, bridge": ((49.470, 6.362), (49.473, 6.385)),
            "Remich-Nennig, bridge": ((49.545, 6.367), (49.540, 6.385)),
        },
    ),
}
TRAVEL_PROFILES = ["car", "truck", "bike", "foot"]
CLASSES = sorted(ALL_ROADS + BIKE_AND_FOOT_WAYS + FERRIES)
METADATA = {"sources": osm_region_multimodal.SOURCE_TABLE}
# The world of the rules of three
WORLD_NODES, WORLD_NODES_OF_REGION = 170e6, 5.3e6
WORLD_HUBS, WORLD_BORDER_NODES = 6451, 500_000
WORLD_GB_OF_EXTRACTS = 2.5
MAX_KM_OF_DIFFERENCE = 1e-5


# A merge of every region reads the land of the world and joins the ports by water. The same functions
# took 175 s and 967 MiB for the 3,807 ports of the world (measured in November 2026)
WORLD_SEA_SECONDS, WORLD_SEA_MIB = 240, 1000


# The measures


def say(*words, flush=False):
    """Print a line, and add it to the summary of the job on GitHub."""
    line = " ".join(map(str, words))
    print(line, flush=flush)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and not line.startswith("SAMPLE"):
        with open(summary, "a") as file:
            file.write(f"    {line}\n")  # four spaces: a block of code


def read_private_mib():
    # `RssAnon` leaves out the pages of a mapped file, which the system frees when it needs memory
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("RssAnon"):
                return int(line.split()[1]) / 1024


def free_unused_memory():
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


class Meter:
    """The measures of the steps that run. A thread reads the memory and the disk."""

    def __init__(self, folder):
        self.folder, self.running, self.done = folder, [], []
        threading.Thread(target=self._watch, daemon=True).start()

    def _get_free_gb(self):
        return shutil.disk_usage(self.folder).free / 1e9

    def _read(self):
        private, free = read_private_mib(), self._get_free_gb()
        for step in list(self.running):
            step["peak_mib"] = max(step["peak_mib"], private)
            step["lowest_free_gb"] = min(step["lowest_free_gb"], free)
        return private, free

    def _watch(self):
        last_sample = time.time()
        while True:
            private, free = self._read()
            if self.running and time.time() - last_sample > 60:
                last_sample = time.time()
                name = self.running[-1]["step"]
                say(
                    f"SAMPLE {name}: {private:.0f} MiB private, {free:.1f} GB free",
                    flush=True,
                )
            time.sleep(0.2)

    @contextmanager
    def measure(self, name, **counts):
        # Give the freed memory back to the system: it would hide the need of the next step
        free_unused_memory()
        private, free = self._read()
        step = {"step": name, "before_mib": private, "peak_mib": private}
        step |= {"free_before_gb": free, "lowest_free_gb": free, **counts}
        self.running.append(step)
        began = time.time()
        try:
            yield step
        finally:
            step["seconds"] = time.time() - began
            self._read()  # the peak
            free_unused_memory()
            step["after_mib"], step["free_after_gb"] = self._read()
            self.running.remove(step)
            self.done.append(step)
            rounded = {
                k: round(v, 2) if isinstance(v, float) else v
                for k, v in step.items()
            }
            say("STEP", json.dumps(rounded), flush=True)

    def wrap(self, owner, name):
        """Measure each call of the function `name` of a module or of a class."""
        function = getattr(owner, name)

        def measured(*args, **kwargs):
            with self.measure(name) as step:
                result = function(*args, **kwargs)
                if name == "_find_runs":
                    step["runs"] = len(result[0])
                if name == "_list_connecting_nodes":
                    step["connecting_nodes"] = len(args[0].connecting_nodes)
                if name == "_find_components":
                    step["nodes_of_small_graph"] = len(
                        args[0].components[-1][0]
                    )
            return result

        setattr(owner, name, measured)


# The commands


def get_slug(region):
    return region.rpartition("/")[2]


def list_source_files(folder):
    """Return the path of each source, without the extracts. The first call downloads them."""
    pipeline = types.SimpleNamespace(
        SOURCE_TABLE=[
            row for row in METADATA["sources"] if row["name"] != "osm"
        ],
        download=osm_region_multimodal.download,
    )
    files, _ = network_builder._download_sources(
        pipeline, None, {}, folder / "sources"
    )
    return files


def get_extract(folder, region):
    return folder / "sources" / f"{get_slug(region)}.osm.pbf"


def get_polygon_files(folder, regions):
    return {
        get_slug(r): folder / "sources" / f"{get_slug(r)}.poly" for r in regions
    }


def get_region_file(folder, region):
    return folder / "regions" / f"{get_slug(region)}.scgraph"


def download_sources(meter, folder, regions):
    (folder / "sources").mkdir(parents=True, exist_ok=True)
    session = downloads.create_retry_session()
    # The extracts come first: a runner that their server refuses fails at once
    for region in regions:
        for url, path in (
            (
                f"{region}.poly",
                get_polygon_files(folder, [region])[get_slug(region)],
            ),
            (f"{region}-{DATE}.osm.pbf", get_extract(folder, region)),
        ):
            if not path.exists():
                with meter.measure(f"download {url}"):
                    downloads.download_file(
                        f"https://download.geofabrik.de/{url}", path, session
                    )
    with meter.measure("download the other sources"):
        list_source_files(folder)


def get_build_options(folder):
    return {
        "travel_profiles": TRAVEL_PROFILES,
        "classes": CLASSES,
        "add_elevations": True,
        "cache_dir": folder / "tiles",
    }


def build_region(meter, folder, regions, region):
    files = {
        **list_source_files(folder),
        "osm": str(get_extract(folder, region)),
    }
    get_region_file(folder, region).parent.mkdir(exist_ok=True)
    gigabytes = os.path.getsize(files["osm"]) / 1e9
    with meter.measure(
        f"build {get_slug(region)}", extract_gb=gigabytes
    ) as step:
        region_files.build_region_file(
            files,
            get_polygon_files(folder, regions),
            get_slug(region),
            get_region_file(folder, region),
            METADATA,
            **get_build_options(folder),
        )
    step["file_mb"] = os.path.getsize(get_region_file(folder, region)) / 1e6
    ratio = WORLD_GB_OF_EXTRACTS / gigabytes
    say(
        f"WORLD W1, W2 ({get_slug(region)}): {step['seconds'] * ratio / 3600:.2f} h of 5, "
        f"{step['peak_mib'] * ratio / 953.7:.1f} GB of 12. The file has {step['file_mb']:.0f} MB"
    )


def build_one(meter, folder, regions):
    extract = folder / "sources" / "all.osm.pbf"
    if not extract.exists():
        with meter.measure("merge the extracts"):
            merge_extracts(
                [get_extract(folder, region) for region in regions], extract
            )
    files = {**list_source_files(folder), "osm": str(extract)}
    with meter.measure("build at once"):
        network = osm_region_multimodal.build(
            files, **get_build_options(folder)
        )
        network_builder.write_network(network, folder / "one.scgraph", METADATA)


STEPS_WITH_CONNECTING_NODES = (
    "_build_connecting_graph",
    "_write_connecting_part",
)
# Inside `_join_sea_lanes_at_hubs`: the steps that do not grow with the nodes
STEPS_OF_SEA = (
    (region_files.osm_region_multimodal, "read_sea_lanes"),
    (region_files.osm_region_multimodal, "build_land_mask"),
    (region_files.step2_hub_connectors, "join_networks_at_hubs"),
)
STEPS_OF_MERGE = (
    "_list_connecting_nodes",
    "_build_connecting_graph",
    "_choose_connectors",
    "_find_components",
    "_write_part_of_region",
    "_write_connecting_part",
    "_find_runs",
    "_join_parts",
)


def count_effects():
    """Count what three parts of the merge change, to say whether their lines are worth it.
    The lines `EFFECT` give the counts."""
    changed_climbs = []
    add_climb = region_merging._Merge._add_climb
    choose_connectors = region_merging._Merge._choose_connectors

    def add_climb_and_count(self, edge, *nodes):
        names = ("edge_elevation_gains_dm", "edge_elevation_losses_dm")
        before = sum(edge[name] for name in names)
        add_climb(self, edge, *nodes)
        changed_climbs.append((sum(edge[name] for name in names) - before) / 10)

    def choose_connectors_and_count(self):
        changed = sorted(x for x in changed_climbs if x)
        say(
            f"EFFECT climbs: {len(changed)} of {len(changed_climbs)} edges at the connecting "
            f"nodes get a climb from the merge, the largest {max(changed, default=0)} m"
        )
        changed_climbs.clear()
        graph = self.connecting_graph
        offered = graph["edge_travel_profile_access"][:]
        choose_connectors(self)
        chosen = graph["edge_travel_profile_access"]
        inner_modes, count = graph["node_mode_ids"], Counter()
        for i in range(len(self.connecting_nodes)):
            if inner_modes[i] not in self.hub_node_mode_ids:
                continue
            for profile_id in range(self.travel_profile_count):
                edges_of_mode = {}
                for e in range(*graph["node_first_edge_ids"][i : i + 2]):
                    v = graph["edge_destination_node_ids"][e]
                    if (
                        v >= len(self.connecting_nodes)
                        and offered[e] >> profile_id & 1
                    ):
                        edges_of_mode.setdefault(inner_modes[v], []).append(e)
                for edges in edges_of_mode.values():
                    shortest = min(
                        edges, key=graph["metric_length"].__getitem__
                    )
                    count["choices"] += 1
                    count["with several offers"] += len(edges) > 1
                    count["not the shortest"] += (
                        not chosen[shortest] >> profile_id & 1
                    )
        say(
            "EFFECT connectors, by hub, travel profile and network:",
            dict(count),
        )

    region_merging._Merge._add_climb = add_climb_and_count
    region_merging._Merge._choose_connectors = choose_connectors_and_count


def count_dead_ends_behind_border_nodes(arrays):
    ids, first = arrays["external_node_ids"], arrays["node_first_edge_ids"]
    ends, dead_ends = arrays["edge_destination_node_ids"], set()
    for u, place in enumerate(ids):
        if place >= FIRST_BORDER_NODE_ID:
            for v in ends[first[u] : first[u + 1]]:
                if {ids[w] for w in ends[first[v] : first[v + 1]]} == {place}:
                    dead_ends.add(ids[v])
    return len(dead_ends)


def merge(meter, folder, regions):
    paths = [get_region_file(folder, region) for region in regions]
    region_bytes = sum(map(os.path.getsize, paths))
    node_counts, hubs = [], set()
    for path in paths:
        arrays, header = network_file.read(path, mapped=True)
        node_counts.append(len(arrays["external_node_ids"]))
        modes = build_node_mode_ids(header["node_modes"])
        hubs.update(
            (m, i) for m, i in zip(modes, arrays["external_node_ids"]) if m > 2
        )
        say(
            f"EFFECT dead ends behind a border node of {path.stem}:",
            count_dead_ends_behind_border_nodes(arrays),
        )
    count_effects()
    counts = {
        "nodes": sum(node_counts),
        "largest_region": max(node_counts),
        "hubs": len(hubs),
    }
    say(
        "nodes of the regions",
        node_counts,
        "MB of the region files",
        round(region_bytes / 1e6),
    )
    for name in STEPS_OF_MERGE:
        meter.wrap(region_merging._Merge, name)
    for name in ("_join_sea_lanes_at_hubs", "write_network"):
        meter.wrap(region_files, name)
    for owner, name in STEPS_OF_SEA:
        meter.wrap(owner, name)
    files = list_source_files(folder)
    with meter.measure("merge", **counts) as whole:
        digest = region_files.merge_region_files(
            paths, files, folder / "merged.scgraph", METADATA
        )
    print_world_estimate(meter.done, whole, region_bytes)
    with meter.measure("merge in the other order"):
        other = region_files.merge_region_files(
            paths[::-1], files, folder / "other_order.scgraph", METADATA
        )
    os.remove(folder / "other_order.scgraph")
    say(
        f"P7 the order of the files changes no byte: {digest == other} ({digest})"
    )


def print_world_estimate(steps, whole, region_bytes):
    """Apply the rules of three W3, W4 and W5 to the steps of a merge."""
    steps = [step for step in steps if step is not whole and "seconds" in step]
    connecting_nodes = next(
        s["connecting_nodes"] for s in steps if "connecting_nodes" in s
    )
    node_ratio = WORLD_NODES / whole["nodes"]
    connecting_ratio = max(
        1,
        (connecting_nodes + WORLD_HUBS + 3 * WORLD_BORDER_NODES)
        / connecting_nodes,
    )
    region_ratio = WORLD_NODES_OF_REGION / whole["largest_region"]
    # A step that holds others is not counted twice
    own_seconds = Counter()
    for step in steps:
        own_seconds[step["step"]] += step["seconds"]
    profiles = len(TRAVEL_PROFILES)
    components = [s for s in steps if s["step"] == "_find_components"]
    own_seconds["_choose_connectors"] -= sum(
        s["seconds"] for s in components[:profiles]
    )
    own_seconds["_join_parts"] -= own_seconds["_find_runs"]
    for _, name in STEPS_OF_SEA:
        own_seconds["_join_sea_lanes_at_hubs"] -= own_seconds[name]
    own_seconds["other steps"] = whole["seconds"] - sum(own_seconds.values())
    # The memory of the components grows with the nodes of the small graph. A part of them are the
    # connecting nodes. The others are the components of each region: most have one node, on a
    # way that is closed to the travel profile
    small_nodes = max(s["nodes_of_small_graph"] for s in components)
    small_ratio = (
        (small_nodes - connecting_nodes) * node_ratio
        + connecting_nodes * connecting_ratio
    ) / small_nodes
    memory_ratios = {
        "_list_connecting_nodes": connecting_ratio,
        "_choose_connectors": small_ratio,
        "_find_components": small_ratio,
        "_write_part_of_region": region_ratio,
    }
    say(
        f"WORLD ratios: nodes {node_ratio:.0f}, connecting nodes {connecting_ratio:.0f}, "
        f"largest region {region_ratio:.0f}, small graph {small_ratio:.0f} ({small_nodes} nodes here)"
    )
    hours, memory_gb, kept_mib = 0, 0, whole["before_mib"]
    for name in [
        "_join_sea_lanes_at_hubs",
        *STEPS_OF_MERGE,
        "write_network",
        "other steps",
    ]:
        ratio = node_ratio
        if name in STEPS_WITH_CONNECTING_NODES:
            ratio = connecting_ratio
        calls = [s for s in steps if s["step"] == name]
        if (
            name == "_find_components"
        ):  # the first calls are inside the choice of the connectors
            calls = calls[profiles:]
        work_ratio = kept_ratio = memory_ratios.get(name, ratio)
        work_mib = max(
            (s["peak_mib"] - s["before_mib"] for s in calls), default=0
        )
        kept = (
            max(0, calls[-1]["after_mib"] - calls[0]["before_mib"])
            if calls
            else 0
        )
        if (
            name == "_join_sea_lanes_at_hubs"
        ):  # the same sea lanes, and the land of the world
            work_mib, work_ratio, kept_ratio = WORLD_SEA_MIB, 1, 1
        peak_gb = (kept_mib + work_mib * max(1, work_ratio)) / 953.7
        if name != "_find_runs":  # inside the join of the parts
            kept_mib += kept * kept_ratio
        world_hours = own_seconds[name] * ratio / 3600
        if name == "_join_sea_lanes_at_hubs":
            world_hours += WORLD_SEA_SECONDS / 3600
        hours, memory_gb = hours + world_hours, max(memory_gb, peak_gb)
        say(
            f"WORLD {name}: {own_seconds[name]:.1f} s x {ratio:.0f} = {world_hours:.2f} h, "
            f"{work_mib:.0f} MiB of work, {kept:.1f} kept, peak {peak_gb:.1f} GB"
        )
    say(
        f"WORLD W3 time of the merge: {hours:.1f} h (limit 4, design refuted over 20)"
    )
    say(f"WORLD W4 memory of the merge: {memory_gb:.1f} GB (limit 12)")
    used_gb = whole["free_before_gb"] - whole["lowest_free_gb"]
    needed_gb = (region_bytes / 1e9 + used_gb) * node_ratio
    say(
        f"WORLD W5 disk of the merge: {needed_gb:.0f} GB "
        f"(free here: {whole['free_before_gb'] + region_bytes / 1e9:.0f}). "
        f"Here {used_gb / region_bytes * 1e9:.2f} times the region files"
    )


# The comparison


class Network:
    """A network file, with the graph of a travel profile."""

    def __init__(self, path):
        self.arrays, self.header = network_file.read(path, mapped=True)
        self.ids = self.arrays["external_node_ids"]
        self.modes = build_node_mode_ids(self.header["node_modes"])
        self.class_names = [row["name"] for row in self.header["classes"]]

    def get_point(self, u):
        return tuple(
            x / 1e7 for x in self.arrays["node_points"][2 * u : 2 * u + 2]
        )

    def list_edges(self, u):
        return range(*self.arrays["node_first_edge_ids"][u : u + 2])

    def find_nodes(self, places):
        """Return the nodes of each place, as {(node mode, external id): [node, ...]}."""
        nodes = {}
        for u, place in enumerate(zip(self.modes, self.ids)):
            if place in places:
                nodes.setdefault(place, []).append(u)
        return nodes

    def build_graph(self, profile_id, has_climb=False, only_roads=False):
        arrays, infinity = self.arrays, float("inf")
        weights = arrays["metric_length"]
        if has_climb:
            gains, losses = (
                arrays[f"edge_elevation_{x}_dm"] for x in ("gains", "losses")
            )
            weights = [
                km + (gain + loss) / 1e4
                for km, gain, loss in zip(weights, gains, losses)
            ]
        is_open = bytes(x >> profile_id & 1 for x in range(256))
        flags = bytes(arrays["edge_travel_profile_access"]).translate(is_open)
        if only_roads:
            kept = {*CLASSES}
            is_road = bytes(
                i < len(self.class_names) and self.class_names[i] in kept
                for i in range(256)
            )
            flags = bytes(
                map(
                    min,
                    flags,
                    bytes(arrays["edge_class_ids"]).translate(is_road),
                )
            )
        return Graph._from_edge_arrays(
            array("i", arrays["node_first_edge_ids"]),
            array("i", arrays["edge_destination_node_ids"]),
            array(
                "d",
                (w if flag else infinity for w, flag in zip(weights, flags)),
            ),
        )

    def flag_nodes_of_largest_component(self, profile_id):
        first, ends = (
            self.arrays[n]
            for n in ("node_first_edge_ids", "edge_destination_node_ids")
        )
        is_open = bytes(x >> profile_id & 1 for x in range(256))
        flags = bytes(self.arrays["edge_travel_profile_access"]).translate(
            is_open
        )
        labels, sizes = find_strongly_connected_components(
            *build_graph_of_flagged_edges(first, ends, flags)
        )
        largest = max(range(len(sizes)), key=sizes.__getitem__)
        return bytes(label == largest for label in labels)

    def list_connectors(self):
        """Return the connectors of each hub, as {hub: {(end, access, m)}}."""
        connectors = {}
        for u, mode in enumerate(self.modes):
            if mode > 2:
                connectors[mode, self.ids[u]] = {
                    (
                        self.modes[v],
                        self.ids[v],
                        self.arrays["edge_travel_profile_access"][e],
                        round(1000 * self.arrays["metric_length"][e]),
                    )
                    for e in self.list_edges(u)
                    for v in [self.arrays["edge_destination_node_ids"][e]]
                }
        return connectors


def group_by_cell(points):
    """Return the 0.1 degree cells within about 20 km of the points."""
    cells = set()
    for latitude, longitude in points:
        for i in range(-2, 3):
            for j in range(-3, 4):
                cells.add((int(latitude * 10) + i, int(longitude * 10) + j))
    return cells


def draw_pairs(rng, nodes_of_region, origin_count, destination_count):
    """Return [(origin, destinations)], each destination in another region than the origin."""
    regions = [
        r
        for r, nodes in nodes_of_region.items()
        if len(nodes) >= destination_count
    ]
    pairs = []
    for i in range(origin_count):
        region = regions[i % len(regions)]
        others = [n for r in regions if r != region for n in nodes_of_region[r]]
        pairs.append(
            (
                rng.choice(nodes_of_region[region]),
                rng.sample(others, destination_count),
            )
        )
    return pairs


def compare_routes(meter, name, networks, nodes, graphs, pairs, unit):
    """Print how the weights of the routes differ, and return the pairs that differ."""
    differences, bad, missing = [], [], 0
    with meter.measure(name):
        for origin, destinations in pairs:
            weights = [
                graph.get_shortest_path_tree(nodes_of[origin][0])["weights"]
                for graph, nodes_of in zip(graphs, nodes)
            ]
            for destination in destinations:
                one, merged = (
                    min(
                        (w[u] for u in nodes_of[destination]),
                        default=float("inf"),
                    )
                    for w, nodes_of in zip(weights, nodes)
                )
                if one == merged == float("inf"):
                    missing += 1
                    continue
                differences.append(abs(merged - one))
                if not abs(merged - one) <= MAX_KM_OF_DIFFERENCE:
                    bad.append(
                        (origin, destination, round(one, 4), round(merged, 4))
                    )
    differences.sort()
    say(
        f"{name}: {len(differences)} routes, {missing} without a route, {len(bad)} differ by over 1 cm, "
        f"{sum(d > 0.01 for d in differences)} by over 10 {unit}, "
        f"largest {1000 * max(differences, default=0):.6f} {unit}"
    )
    for origin, destination, one, merged in bad[:5]:
        say(
            "   from",
            origin,
            "to",
            destination,
            "one build",
            one,
            "merged",
            merged,
        )
    return bad


def compare(meter, folder, regions, links):
    merged = Network(folder / "merged.scgraph")
    border_points = [
        merged.get_point(u)
        for u, i in enumerate(merged.ids)
        if i >= FIRST_BORDER_NODE_ID
    ]
    say(
        "border nodes",
        len(set(border_points)),
        "nodes of the merged network",
        len(merged.ids),
    )
    has_one = (folder / "one.scgraph").exists()
    one = Network(folder / "one.scgraph") if has_one else None
    if one is None:
        return compare_with_regions(meter, folder, regions, links, merged)
    say("nodes of one build", len(one.ids))
    # P6: the places. An artificial node of a split has a negative id
    places = [
        {p for p in zip(n.modes, n.ids) if 0 < p[1] < FIRST_BORDER_NODE_ID}
        for n in (one, merged)
    ]
    lost = places[0] - places[1]
    say(
        f"P6 places: {len(places[0])} in one build, {len(lost)} lost, "
        f"{1e4 * len(lost) / len(places[0]):.2f} in 10,000 (limit 1), "
        f"{len(places[1] - places[0])} more in the merged network"
    )
    common = places[0] & places[1]
    del places, lost
    # P4: the hubs
    compare_hubs(one, merged, border_points)
    # The road nodes of one build, by region, near a border and everywhere
    polygons = [
        read_region_polygon(p)
        for p in get_polygon_files(folder, regions).values()
    ]
    near_cells, rng = group_by_cell(border_points), random.Random(1)
    road_ids = [
        u
        for u in range(len(one.ids))
        if one.modes[u] == 0 and (0, one.ids[u]) in common
    ]
    everywhere = rng.sample(road_ids, min(60_000, len(road_ids)))
    near = [
        u
        for u in road_ids
        if tuple(int(10 * x) for x in one.get_point(u)) in near_cells
    ]
    near = rng.sample(near, min(60_000, len(near)))

    def group_by_region(node_ids, flags):
        groups = {}
        for u in node_ids:
            if flags[u]:
                point = one.get_point(u)
                r = next(
                    (i for i, p in enumerate(polygons) if p.contains(point)),
                    None,
                )
                if r is not None:
                    groups.setdefault(r, []).append((0, one.ids[u]))
        return groups

    samples = [
        (u, one.get_point(u))
        for u in road_ids[:: max(1, len(road_ids) // 2_000_000)]
    ]
    for profile_id, profile in enumerate(TRAVEL_PROFILES):
        flags = one.flag_nodes_of_largest_component(profile_id)
        near_pairs = draw_pairs(rng, group_by_region(near, flags), 20, 50)
        far_pairs = draw_pairs(rng, group_by_region(everywhere, flags), 20, 50)
        link_pairs = {}
        for name, ends in links.items():
            around = [[], []]
            for u, point in samples:
                for i, end in enumerate(ends):
                    if (
                        flags[u]
                        and abs(point[0] - end[0]) < 0.05
                        and abs(point[1] - end[1]) < 0.08
                    ):
                        around[i].append(
                            (haversine(point, end), (0, one.ids[u]))
                        )
            if min(map(len, around)) < 20:
                say(
                    f"P2 {profile} {name}: under 20 nodes near an end",
                    list(map(len, around)),
                )
                continue
            link_pairs[name] = [
                (min(around[0])[1], [p for _, p in rng.sample(around[1], 20)])
            ]
        wanted = {
            place
            for pairs in (near_pairs, far_pairs, *link_pairs.values())
            for origin, destinations in pairs
            for place in (origin, *destinations)
        }
        nodes = [network.find_nodes(wanted) for network in (one, merged)]
        for has_climb in (False, True):
            with meter.measure(
                f"graphs {profile} {'climb' if has_climb else 'km'}"
            ):
                graphs = [
                    n.build_graph(profile_id, has_climb, only_roads=True)
                    for n in (one, merged)
                ]
            rule = "P5" if has_climb else "P1"
            unit = "m of km and climb" if has_climb else "m"
            compare_routes(
                meter,
                f"{rule} {profile} near the borders",
                (one, merged),
                nodes,
                graphs,
                near_pairs,
                unit,
            )
            if not has_climb:
                for name, pairs in link_pairs.items():
                    compare_routes(
                        meter,
                        f"P2 {profile} {name}",
                        (one, merged),
                        nodes,
                        graphs,
                        pairs,
                        unit,
                    )
                    say(
                        "   ",
                        describe_route(one, graphs[0], nodes[0], pairs[0]),
                    )
        graphs = [n.build_graph(profile_id) for n in (one, merged)]
        compare_routes(
            meter,
            f"P3 {profile} every edge mode",
            (one, merged),
            nodes,
            graphs,
            far_pairs,
            "m",
        )


def describe_route(network, graph, nodes, pair):
    """Return the km of each class on the route to the first destination."""
    origin, (destination, *_) = pair
    tree = graph.get_shortest_path_tree(nodes[origin][0])
    v, km = min(nodes[destination], key=tree["weights"].__getitem__), Counter()
    if tree["weights"][v] == float("inf"):
        return "no route"
    while (u := tree["predecessors"][v]) >= 0:
        e = next(
            e
            for e in network.list_edges(u)
            if network.arrays["edge_destination_node_ids"][e] == v
        )
        km[
            network.class_names[network.arrays["edge_class_ids"][e]]
        ] += network.arrays["metric_length"][e]
        v = u
    return {name: round(value, 1) for name, value in km.most_common(5)}


def compare_hubs(one, merged, border_points):
    names = [row["name"] for row in one.header["node_modes"]]
    connectors = one.list_connectors(), merged.list_connectors()
    points = {
        (m, i): one.get_point(u)
        for u, (m, i) in enumerate(zip(one.modes, one.ids))
        if m > 2
    }
    points |= {
        (m, i): merged.get_point(u)
        for u, (m, i) in enumerate(zip(merged.modes, merged.ids))
        if m > 2
    }
    counts, bad = Counter(), Counter()
    for hub, point in sorted(points.items()):
        is_near = any(haversine(point, b) < 50 for b in border_points)
        kind = names[hub[0]], "near a border" if is_near else "far"
        counts[kind] += 1
        first, second = (c.get(hub) for c in connectors)
        if first != second:
            bad[kind] += 1
            say(
                "   hub",
                hub,
                point,
                "one build",
                sorted(first or ()),
                "merged",
                sorted(second or ()),
            )
    for kind, count in sorted(counts.items()):
        say(f"P4 {kind[0]} {kind[1]}: {count} hubs, {bad[kind]} differ")


def compare_with_regions(meter, folder, regions, links, merged):
    """Check the merged network without the network of one build: each link has a route, and a route
    inside a region is not longer than in the region file."""
    say("no network of one build: P1 to P6 have no reference")
    rng = random.Random(1)
    for profile_id, profile in enumerate(TRAVEL_PROFILES):
        graph = merged.build_graph(profile_id, only_roads=True)
        flags = merged.flag_nodes_of_largest_component(profile_id)
        kept = [
            u
            for u in range(len(merged.ids))
            if flags[u] and merged.modes[u] == 0
        ]
        for name, (origin, destination) in links.items():
            u, v = (
                min(kept, key=lambda u: haversine(merged.get_point(u), p))
                for p in (origin, destination)
            )
            km = graph.get_shortest_path_tree(u)["weights"][v]
            say(
                f"{profile} {name}: {km:.1f} km by road, {haversine(origin, destination):.1f} in a straight line"
            )
        for region in regions:
            network = Network(get_region_file(folder, region))
            inside = network.flag_nodes_of_largest_component(profile_id)
            ids = [
                (0, network.ids[u])
                for u in range(len(inside))
                if inside[u] and network.modes[u] == 0
            ]
            ids = [p for p in ids if 0 < p[1] < FIRST_BORDER_NODE_ID]
            pairs = [(rng.choice(ids), rng.sample(ids, 50)) for _ in range(4)]
            wanted = {p for origin, ends in pairs for p in (origin, *ends)}
            nodes = [n.find_nodes(wanted) for n in (network, merged)]
            graphs = [network.build_graph(profile_id, only_roads=True), graph]
            longer = shorter = lost = 0
            for origin, ends in pairs:
                trees = [
                    g.get_shortest_path_tree(n[origin][0])["weights"]
                    for g, n in zip(graphs, nodes)
                ]
                for end in ends:
                    if end not in nodes[1]:
                        lost += 1
                        continue
                    a, b = (
                        min(t[u] for u in n[end]) for t, n in zip(trees, nodes)
                    )
                    longer, shorter = longer + (b > a + 1e-5), shorter + (
                        b < a - 1e-5
                    )
            say(
                f"{profile} inside {get_slug(region)}: {longer} longer, {shorter} shorter, {lost} lost, of 200"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument(
        "command", choices=["sources", "region", "merge", "one", "compare"]
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--set", choices=list(SETS), default="nordic")
    parser.add_argument("--region")
    arguments = parser.parse_args()
    # The steps of a build log their durations and their counts at DEBUG
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    logging.getLogger("scgraph").setLevel(logging.DEBUG)
    folder, (regions, links) = arguments.folder.resolve(), SETS[arguments.set]
    folder.mkdir(parents=True, exist_ok=True)
    meter = Meter(folder)
    say(
        "C++ extension:",
        has_cpp(),
        "free disk GB:",
        round(shutil.disk_usage(folder).free / 1e9, 1),
    )
    with meter.measure(f"command {arguments.command}"):
        if arguments.command == "sources":
            download_sources(meter, folder, regions)
        elif arguments.command == "region":
            build_region(meter, folder, regions, arguments.region)
        elif arguments.command == "one":
            build_one(meter, folder, regions)
        elif arguments.command == "merge":
            merge(meter, folder, regions)
        else:
            compare(meter, folder, regions, links)


if __name__ == "__main__":
    main()
