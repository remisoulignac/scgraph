"""Merge the networks of several regions into one network, region after region.

WHAT IT ANSWERS

`merge_networks` takes the network of each region and one more network, with the sea lanes and
the hubs. It returns the arrays of the network of all the regions. A route of this network has
the length that it has in a network built at once.

WHAT IT READS

The arrays of the network file of each region (`scgraph.pipelines.region_files`). These arrays
are views of a file, so a network does not need to fit in memory. The regions share two kinds
of nodes:

- A "border node" is in the middle of a road that crosses a border. Its external id is
  `FIRST_BORDER_NODE_ID` or more, and the two regions give it the same id. In the network of a
  region, the road ends there.
- A "hub" is a port, an airport or a rail terminal. A region holds each hub near its roads,
  with the connectors from the hub to its roads and to its railways.

Any other node is an "inner node" of one region.

HOW THE DATA IS STORED

The merge makes one "part" for each region, and one more part.

- The part of a region holds its inner nodes, and the edges that leave them.
- The "connecting part" holds the border nodes, the hubs and the sea nodes, once each, and the
  edges that leave them.

Example: the way 7 joins the node 2 of the region A to the node 3 of the region B, and the
border node b is in its middle. The part A holds the edge 2 -> b, the part B holds the edge
3 -> b, and the connecting part holds the edges b -> 2 and b -> 3.

An edge of a part may go to a node of another part. So each part numbers its own nodes and the
"outside nodes" where its edges go. The outside nodes have no edge in this part.

HOW A ROUTE PASSES A BORDER NODE

A route must not turn back at b: this place is not a junction. The network of a region forbids
it, as it forbids a turn at a junction. A route that comes from the node 2 arrives at a second
node b_A with the external id of b, and no edge leaves b_A in the region A
(`scgraph.network_model.turn_restrictions`). The merge gives to b_A the edges of b in the other
regions: b_A -> 3. The node b itself keeps the edges to both sides, for a route that starts
there.

HOW A MERGE RUNS

1. List the connecting nodes (`_list_connecting_nodes`), and build the graph of the edges that
   leave them (`_build_connecting_graph`).
2. Choose the connectors of each hub (`_choose_connectors`). Each region offers some. For each
   travel profile and each node mode, the merge keeps one, by the rule of one build: the node
   in the largest component of the whole network, then the shortest connector.
3. Find the strongly connected components of the whole network, for each travel profile
   (`_find_components`). A search in one region gives the components of this region. They are
   the nodes of a "small graph", with the connecting nodes and with the edges between two
   components. The components of the small graph give those of the network. Example: the
   component X of the region A has a road to the border node b, and a road comes back from b
   to X. Then X and b are in one component of the network.
4. Region after region, keep the nodes and the edges of the kept components, and write the part
   to the disk (`_write_part`).
5. Give the new node ids (`_find_runs`). The nodes of a network file are in the order of their
   Hilbert key. Each part has this order. The merge of the keys gives the "runs": the nodes that
   follow each other in one part and in the network. Example: the part A has the keys 1, 2 and
   7, and the part B has the keys 4 and 5. The runs are 1 2 of A, 4 5 of B, and 7 of A.
6. Array after array, write the runs in their order, with the new ids (`_join_parts`).

WHY THE RESULT DOES NOT DEPEND ON THE ORDER OF THE BUILDS

The caller gives the regions in the order of their names. Two nodes with the same key are in
the order of their parts, then in the order of their part.
"""

import heapq
import mmap
import os
from array import array
from collections import defaultdict
from collections.abc import Sequence
from itertools import accumulate, chain, compress, count, repeat, takewhile
from operator import sub

from scgraph.geometry.coordinates import UNITS_PER_DEGREE, encode_coordinates
from scgraph.geometry.hilbert import hilbert_key
from scgraph.network_assembly.assembly import (
    FIRST_BORDER_NODE_ID,
    keep_components_of_each_travel_profile,
    renumber_nodes,
)
from scgraph.network_model import network_file
from scgraph.network_model.array_views import EdgeShapes
from scgraph.network_model.reversed_shapes import remove_reversed_shapes
from scgraph.network_model.travel_profile_access import (
    OPEN_TO_EVERY_TRAVEL_PROFILE,
    flag_edges_open_to,
)
from scgraph.search.components import (
    build_graph_of_flagged_edges,
    find_strongly_connected_components,
)

_ARRAYS_OF_FIRST_IDS = ("node_first_edge_ids", "edge_first_shape_point_ids")


def merge_networks(
    networks: Sequence[dict],
    sea_network: dict,
    *,
    hub_node_mode_ids: Sequence[int],
    travel_profile_count: int,
    min_node_count_of_component: int | None,
    folder: str | os.PathLike,
) -> dict[str, memoryview]:
    """Merge the networks of several regions (module docstring).

    Args:
        networks: The arrays of the network of each region, with `node_mode_ids`. The arrays
            of all the regions have the same names.
        sea_network: The sea lanes, every hub of the merged network, the connectors between
            both and the flights, with the same arrays. It has no
            elevations: a sea node is at 0 m, and a region gives the elevation of a hub.
        hub_node_mode_ids: The ids of the node modes of the hubs.
        travel_profile_count: The count of the rows of the travel profile table.
        min_node_count_of_component: The smallest number of nodes of a kept component. None
            keeps only the largest component.
        folder: An empty folder for the arrays of the merge. They take about twice the space
            of the networks.

    Returns:
        The arrays of the merged network, as views of files in `folder`.
    """
    merge = _Merge([*networks, sea_network], folder)
    merge.hub_node_mode_ids = set(hub_node_mode_ids)
    merge.travel_profile_count = travel_profile_count
    merge._list_connecting_nodes()
    merge._build_connecting_graph()
    merge._choose_connectors()
    for travel_profile_id in range(travel_profile_count):
        merge._find_components(travel_profile_id, min_node_count_of_component)
    for region_id in range(len(networks)):
        merge._write_part_of_region(region_id)
    merge._write_connecting_part()
    return merge._join_parts()


class _Merge:
    """The state of one merge.

    A node is `(q, u)`: the node `u` of the network `q`. The network `q` is the region `q`, or
    the sea network, which comes last. The connecting part has the id of the sea network.
    """

    def __init__(self, networks, folder):
        self.networks, self.folder = networks, folder
        self.sea_id = len(networks) - 1
        # The nodes whose edges each connecting node takes. The first of them gives its point
        # and its elevation.
        self.connecting_nodes = []
        # For each network, the connecting node of each of its nodes, or None for a hub that
        # the merge drops
        self.connecting_id_of = [{} for _ in networks]
        # The access of each connector, by its hub and its inner node
        self.connector_access = {}
        # For each travel profile: the component of each node of the small graph, whether the
        # merge keeps a component, the node of the small graph for each node of a part, and the
        # count of the nodes of a component
        self.components = []
        self.parts = [None] * len(self.networks)

    def _list_edges(self, q, u):
        first_edge_ids = self.networks[q]["node_first_edge_ids"]
        return range(first_edge_ids[u], first_edge_ids[u + 1])

    def _get_destination(self, q, e):
        return q, self.networks[q]["edge_destination_node_ids"][e]

    def _list_nodes_of_junction(self, q, u):
        """The nodes with the external id of `u`, from `u`, the first of them
        (`scgraph.network_model.turn_restrictions`)."""
        ids = self.networks[q]["external_node_ids"]
        return takewhile(lambda v: ids[v] == ids[u], range(u, len(ids)))

    # 1. The connecting nodes, and the graph of their edges

    def _list_connecting_nodes(self):
        copies_of_node = defaultdict(lambda: defaultdict(list))
        for q, network in enumerate(self.networks):
            for u, external_id in enumerate(network["external_node_ids"]):
                if (
                    q == self.sea_id
                    or external_id >= FIRST_BORDER_NODE_ID
                    or network["node_mode_ids"][u] in self.hub_node_mode_ids
                ):
                    node = _get_key(network, u), external_id
                    copies_of_node[node][q].append(u)
        for (_, external_id), copies in sorted(copies_of_node.items()):
            # A region comes before the sea network, and a region without an edge that leaves
            # the node comes first: a one-way road arrives from there
            nodes = sorted(
                ((q, node_ids[0]) for q, node_ids in copies.items()),
                key=lambda n: (n[0] == self.sea_id, bool(self._list_edges(*n))),
            )
            if self.sea_id not in copies and external_id < FIRST_BORDER_NODE_ID:
                # A hub that joins one network only
                for q, u in nodes:
                    self.connecting_id_of[q][u] = None
                continue
            for q, u in nodes:
                self.connecting_id_of[q][u] = len(self.connecting_nodes)
            self.connecting_nodes.append(nodes)
            for q, (_, *arrival_node_ids) in copies.items():
                # A route from the region `q` leaves by the edges of the other regions
                others = [node for node in nodes if node[0] != q]
                for u in arrival_node_ids:
                    self.connecting_id_of[q][u] = len(self.connecting_nodes)
                    self.connecting_nodes.append([(q, u), *others])

    def _build_connecting_graph(self):
        """Build the graph of the connecting nodes. The inner nodes where their edges go come
        after them, without an edge."""
        given = self.networks[0]
        nodes = [nodes[0] for nodes in self.connecting_nodes]
        graph_id_of = {
            (q, u): i
            for q, ids in enumerate(self.connecting_id_of)
            for u, i in ids.items()
        }
        columns = defaultdict(list)
        names = network_file.list_arrays_of_entity(given, "edge")
        names.remove("edge_has_reversed_shape")
        shapes = [EdgeShapes(network) for network in self.networks]
        ends, shape_points = columns["edge_destination_node_ids"], []
        columns["edge_first_shape_point_ids"].append(0)
        for i, sources in enumerate(self.connecting_nodes):
            columns["node_first_edge_ids"].append(len(ends))
            for q, u in sources:
                for e in self._list_edges(q, u):
                    network, node = self.networks[q], self._get_destination(
                        q, e
                    )
                    if node not in graph_id_of:
                        graph_id_of[node] = len(nodes)
                        nodes.append(node)
                    ends.append(graph_id_of[node])
                    for point in shapes[q][u].get(node[1], ()):
                        shape_points += point
                    columns["edge_first_shape_point_ids"].append(
                        len(shape_points) // 2
                    )
                    edge = {
                        name: network[name][e] if name in network else 0
                        for name in names
                    }
                    # A sea lane, a flight and their connectors climb nothing
                    if "node_elevations_m" in given and q != self.sea_id:
                        self._add_climb(edge, nodes[i], (q, u), node)
                    for name, value in edge.items():
                        columns[name].append(value)
        for name in network_file.list_arrays_of_entity(given, "node"):
            size = 2 if name == "node_points" else 1
            for q, u in nodes:
                values = self.networks[q].get(name) or bytes(u + 1)
                columns[name] += values[size * u : size * (u + 1)]
        inner_node_count = len(nodes) - len(self.connecting_nodes)
        columns["node_first_edge_ids"] += [len(ends)] * (inner_node_count + 1)
        self.connecting_graph = {
            name: array(memoryview(given[name]).format, values)
            for name, values in columns.items()
        }
        (self.connecting_graph["shape_points"],) = encode_coordinates(
            [shape_points], "int32"
        )
        # The node of a network for each node of the graph
        self.nodes_of_graph = nodes

    def _get_elevation(self, node):
        q, u = node
        return self.networks[q]["node_elevations_m"][u]

    def _add_climb(self, edge, connecting_node, origin, destination):
        """Add to an edge the climb that no region knows.

        Two regions can give two elevations to a border node inside a bridge, because each
        region knows one end of the bridge. Example: the bridge climbs from 10 m to 14 m. The
        region A gives 10 m to its border node, and the region B gives 14 m. A route that
        arrives from A is at 10 m, so its edge in B climbs 4 m more.
        """
        climb = self._get_elevation(origin)
        climb -= self._get_elevation(connecting_node)
        j = self.connecting_id_of[destination[0]].get(destination[1])
        if j is not None:
            climb += self._get_elevation(self.connecting_nodes[j][0])
            climb -= self._get_elevation(destination)
        change = "gains" if climb > 0 else "losses"
        edge[f"edge_elevation_{change}_dm"] += 10 * abs(climb)
        # 1 permille is 1 m in 1 km
        grade = round(abs(climb) / edge["metric_length"]) if climb else 0
        edge["edge_steepest_grades_permille"] = min(
            65535, edge["edge_steepest_grades_permille"] + grade
        )

    # 2. The connectors of the hubs

    def _choose_connectors(self):
        graph = self.connecting_graph
        access = graph["edge_travel_profile_access"]
        ends = graph["edge_destination_node_ids"]
        offered_access, connectors_of_hub = access[:], {}
        for i in range(len(self.connecting_nodes)):
            if graph["node_mode_ids"][i] in self.hub_node_mode_ids:
                edges = range(*graph["node_first_edge_ids"][i : i + 2])
                connectors_of_hub[i] = [
                    e for e in edges if ends[e] >= len(self.connecting_nodes)
                ]
                for e in connectors_of_hub[i]:
                    access[e] = 0
        # Without the connectors, no route goes through a hub from a road to another network
        for travel_profile_id in range(self.travel_profile_count):
            self._find_components(travel_profile_id, None)
        every_bit = (1 << self.travel_profile_count) - 1
        for i, connectors in connectors_of_hub.items():
            for travel_profile_id, component in enumerate(self.components):
                labels, _, small_ids, node_counts = component
                chosen = {}  # the connector of each node mode
                for e in connectors:
                    if offered_access[e] >> travel_profile_id & 1:
                        q, _ = node = self.nodes_of_graph[ends[e]]
                        # The first node of a junction may be alone in its component
                        node_count = max(
                            node_counts[labels[small_ids[q][u]]]
                            for u in self._list_nodes_of_junction(*node)
                        )
                        km = graph["metric_length"][e]
                        rank = -node_count, km, node, e
                        mode = graph["node_mode_ids"][ends[e]]
                        chosen[mode] = min(chosen.get(mode, rank), rank)
                for *_, e in chosen.values():
                    access[e] |= 1 << travel_profile_id
            for e in connectors:
                if access[e] == every_bit:
                    access[e] = OPEN_TO_EVERY_TRAVEL_PROFILE
                node = self.nodes_of_graph[ends[e]]
                self.connector_access[i, node] = access[e]
        self.components.clear()

    # 3. The components

    def _read_access_in_region(self, q):
        """Return the access of each edge of a region after the choice of the connectors. An
        edge that leaves a connecting node gets 0, because the connecting part has it.
        """
        network = self.networks[q]
        access = array("B", network["edge_travel_profile_access"])
        for u, i in self.connecting_id_of[q].items():
            for e in self._list_edges(q, u):
                access[e] = 0
                if network["node_mode_ids"][u] in self.hub_node_mode_ids:
                    # Every node of the junction has the connector to the hub
                    node = self._get_destination(q, e)
                    node_access = self.connector_access.get((i, node), 0)
                    for w in self._list_nodes_of_junction(*node):
                        for k in self._list_edges(q, w):
                            if self._get_destination(q, k) == (q, u):
                                access[k] = node_access
        return access

    def _find_components(self, travel_profile_id, min_node_count_of_component):
        # The small graph: the connecting nodes, then the components of each region
        node_counts, edges = [1] * len(self.connecting_nodes), set()
        small_ids = []  # of the nodes of each part

        def add_edges(graph, access, ids):
            first_edge_ids = graph["node_first_edge_ids"]
            edge_counts = map(sub, first_edge_ids[1:], first_edge_ids[:-1])
            origins = chain.from_iterable(map(repeat, ids, edge_counts))
            ends = map(ids.__getitem__, graph["edge_destination_node_ids"])
            is_open = flag_edges_open_to(travel_profile_id, access)
            edges.update(
                (a, b)
                for a, b in compress(zip(origins, ends), is_open)
                if a != b
            )

        for q, network in enumerate(self.networks[: self.sea_id]):
            access = self._read_access_in_region(q)
            labels, sizes = find_strongly_connected_components(
                *build_graph_of_flagged_edges(
                    network["node_first_edge_ids"],
                    network["edge_destination_node_ids"],
                    flag_edges_open_to(travel_profile_id, access),
                )
            )
            # memoryview casts only to or from bytes
            labels = memoryview(labels).cast("B").cast("i")
            ids = array("i", map(len(node_counts).__add__, labels))
            node_counts += sizes
            for u, i in self.connecting_id_of[q].items():
                if i is not None:
                    ids[u] = i
            add_edges(network, access, ids)
            name = f"small_ids_{q}_{travel_profile_id}"
            small_ids.append(self._write_array(name, ids))
        connecting_ids = array("i", range(len(self.connecting_nodes)))
        for q, u in self.nodes_of_graph[len(connecting_ids) :]:
            connecting_ids.append(small_ids[q][u])
        small_ids.append(connecting_ids)
        graph = self.connecting_graph
        add_edges(graph, graph["edge_travel_profile_access"], connecting_ids)
        edge_counts = [0] * len(node_counts)
        for a, _ in edges:
            edge_counts[a] += 1
        labels, sizes = find_strongly_connected_components(
            array("i", accumulate(edge_counts, initial=0)),
            array("i", (b for _, b in sorted(edges))),
        )
        counts = [0] * len(sizes)
        for label, node_count in zip(labels, node_counts):
            counts[label] += node_count
        if min_node_count_of_component is None:
            is_kept = [False] * len(counts)
            is_kept[counts.index(max(counts))] = True
        else:
            is_kept = [n >= min_node_count_of_component for n in counts]
        self.components.append((labels, is_kept, small_ids, counts))

    # 4. The parts

    def _write_part_of_region(self, q):
        access = self._read_access_in_region(q)
        self._write_part(
            q,
            {**self.networks[q], "edge_travel_profile_access": access},
            {
                u: (self.sea_id, i)
                for u, i in self.connecting_id_of[q].items()
                if i is not None
            },
        )

    def _write_connecting_part(self):
        first_inner_node = len(self.connecting_nodes)
        self._write_part(
            self.sea_id,
            self.connecting_graph,
            {
                i: node
                for i, node in enumerate(self.nodes_of_graph)
                if i >= first_inner_node
            },
        )

    def _write_part(self, part_id, graph, outside_nodes):
        """Write a part to the disk.

        Args:
            part_id: The id of the part.
            graph: The arrays of its nodes and of its outside nodes.
            outside_nodes: For the id in `graph` of each outside node, the id of its part and
                its id there.
        """

        def choose_components(travel_profile_id):
            labels, is_kept, small_ids, _ = self.components[travel_profile_id]
            labels = array("i", map(labels.__getitem__, small_ids[part_id]))
            return bytes(map(is_kept.__getitem__, labels)), labels

        def pack(u):
            # The order of the nodes in the network is the order of these integers
            owner_id, node_id = outside_nodes.get(u, (part_id, u))
            return (_get_key(graph, u) << 16 | owner_id) << 32 | node_id

        access, is_node_kept, is_edge_kept = (
            keep_components_of_each_travel_profile(
                graph["node_first_edge_ids"],
                graph["edge_destination_node_ids"],
                graph["external_node_ids"],
                graph["node_mode_ids"],
                graph["edge_travel_profile_access"],
                self.travel_profile_count,
                None,
                choose_components,
            )
        )
        packed_nodes = sorted(
            map(pack, compress(range(len(is_node_kept)), is_node_kept))
        )
        outside_ids = {pack(u): u for u in outside_nodes}
        part = renumber_nodes(
            {**graph, "edge_travel_profile_access": access},
            [outside_ids.get(n, n & 0xFFFFFFFF) for n in packed_nodes],
            is_edge_kept=is_edge_kept,
        )
        shapes = remove_reversed_shapes(
            part["node_first_edge_ids"],
            part["edge_destination_node_ids"],
            part["edge_first_shape_point_ids"],
            part["shape_points"],
        )
        part.update(zip(network_file.SHAPE_ARRAYS, shapes))
        # The key and the part of each node, and its id in the graph of its part
        part["part_keys"] = array("Q", (n >> 32 for n in packed_nodes))
        part["given_ids"] = array("I", (n & 0xFFFFFFFF for n in packed_nodes))
        self.parts[part_id] = {
            name: self._write_array(f"{name}_{part_id}", values)
            for name, values in part.items()
        }

    # 5 and 6. The merged network

    def _find_runs(self):
        """Return the runs in the order of the network, each as `[part id, first node, last
        node + 1]`, and the new id of each node of each part."""

        def list_nodes(part_id, is_own):
            part = self.parts[part_id]
            nodes = zip(part["part_keys"], part["given_ids"], count())
            return (n for n in nodes if (n[0] & 0xFFFF == part_id) == is_own)

        part_ids = range(len(self.parts))
        new_ids = []
        for q, part in enumerate(self.parts):
            no_ids = array("i", [-1]) * len(part["part_keys"])
            new_ids.append(self._write_array(f"new_ids_{q}", no_ids))
        # The places where each outside node is, by its key and its id
        places_of_node = defaultdict(list)
        for q in part_ids:
            for part_key, given_id, node_id in list_nodes(q, False):
                places_of_node[part_key, given_id].append((q, node_id))
        runs = []
        own_nodes = heapq.merge(*(list_nodes(q, True) for q in part_ids))
        for new_id, (part_key, given_id, node_id) in enumerate(own_nodes):
            part_id = part_key & 0xFFFF
            if runs and runs[-1][::2] == [part_id, node_id]:
                runs[-1][2] += 1
            else:
                runs.append([part_id, node_id, node_id + 1])
            places = places_of_node.get((part_key, given_id), ())
            for q, i in [(part_id, node_id), *places]:
                new_ids[q][i] = new_id
        return runs, new_ids

    def _join_parts(self):
        """Write the arrays of the merged network, and return them."""
        runs, new_ids = self._find_runs()
        merged = {}
        for name, values_of_first_part in self.parts[0].items():
            array_format = network_file.get_array_format(name)
            if array_format is None:
                continue
            size = 2 if name in network_file.POINT_ARRAYS else 1
            holds_first_ids = name in _ARRAYS_OF_FIRST_IDS
            next_id = 0  # of the first edge or shape point of the next run
            with open(os.path.join(self.folder, name), "wb") as file:
                for part_id, *ids in runs:
                    part = self.parts[part_id]
                    # The first and the last node, edge or shape point of the run
                    if array_format.entity != "node":
                        ids = [part["node_first_edge_ids"][i] for i in ids]
                    if array_format.entity == "shape_point":
                        first_ids = part["edge_first_shape_point_ids"]
                        ids = [first_ids[i] for i in ids]
                    values = part[name][size * ids[0] : size * ids[1]]
                    if name == "edge_destination_node_ids":
                        values = map(new_ids[part_id].__getitem__, values)
                        values = array("i", values)
                    elif holds_first_ids:
                        first_id, last_id = (part[name][i] for i in ids)
                        shift = next_id - first_id
                        values = array("i", map(shift.__add__, values))
                        next_id += last_id - first_id
                    file.write(values)
                if holds_first_ids:
                    file.write(array("i", [next_id]))
            merged[name] = self._map_array(name, values_of_first_part.format)
        return merged

    def _write_array(self, name, values):
        with open(os.path.join(self.folder, name), "wb") as file:
            values.tofile(file)
        return self._map_array(name, values.typecode)

    def _map_array(self, name, typecode):
        with open(os.path.join(self.folder, name), "r+b") as file:
            if not os.fstat(file.fileno()).st_size:  # `mmap` refuses it
                return memoryview(array(typecode))
            return memoryview(mmap.mmap(file.fileno(), 0)).cast(typecode)


def _get_key(network, node_id):
    latitude, longitude = network["node_points"][2 * node_id : 2 * node_id + 2]
    return hilbert_key(
        latitude / UNITS_PER_DEGREE,
        longitude / UNITS_PER_DEGREE,
        network["node_mode_ids"][node_id],
    )
