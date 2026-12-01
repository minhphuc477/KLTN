import networkx as nx
import numpy as np
import pytest

from src.core.definitions import ROOM_HEIGHT, ROOM_WIDTH, SEMANTIC_PALETTE
from src.pipeline.spatial_utils import carve_room_connection
from src.pipeline.room_stitching import (
    build_stitched_room_layout,
    build_room_canvas_from_slots,
    carve_room_connection_between_bboxes,
    compute_graph_edge_realization_metrics,
    compute_layout_quality_metrics,
    compute_graph_aware_room_slots,
)
from src.data_processing.visual_integration import make_stitched_for_single_room
from src.zelda_data.stitching.connectivity import connect_doors
from src.zelda_data.stitching.stitch_orchestration import (
    build_global_grid_from_rooms,
    build_stitched_room_layout_from_rooms,
)


def test_build_room_canvas_from_slots_returns_offsets_and_layout():
    room_grids = {
        "a": np.full((4, 3), 1, dtype=np.int32),
        "b": np.full((4, 5), 2, dtype=np.int32),
    }
    slot_positions = {
        "a": (0, 0),
        "b": (0, 1),
    }

    stitched = build_room_canvas_from_slots(
        room_grids=room_grids,
        slot_positions=slot_positions,
        fill_tile=0,
    )

    assert stitched.dungeon_grid.shape == (4, 8)
    assert stitched.room_offsets["a"] == (0, 0)
    assert stitched.room_offsets["b"] == (0, 3)
    assert stitched.layout_map["a"] == (0, 0, 2, 3)
    assert stitched.layout_map["b"] == (3, 0, 7, 3)


def test_build_room_canvas_rejects_duplicate_slots_instead_of_overwriting():
    room_grids = {
        "a": np.full((4, 3), 1, dtype=np.int32),
        "b": np.full((4, 3), 2, dtype=np.int32),
    }

    with pytest.raises(ValueError, match="overlapping slot assignments"):
        build_room_canvas_from_slots(
            room_grids=room_grids,
            slot_positions={"a": (0, 0), "b": (0, 0)},
            fill_tile=0,
        )


def test_build_room_canvas_rejects_incomplete_slot_mapping():
    room_grids = {
        "a": np.full((4, 3), 1, dtype=np.int32),
        "b": np.full((4, 3), 2, dtype=np.int32),
    }

    with pytest.raises(ValueError, match="missing_slots=.*b"):
        build_room_canvas_from_slots(
            room_grids=room_grids,
            slot_positions={"a": (0, 0)},
            fill_tile=0,
        )


def test_build_global_grid_from_rooms_uses_shared_canvas_builder():
    class _Room:
        def __init__(self, semantic_grid):
            self.semantic_grid = semantic_grid

    rooms = {
        (0, 0): _Room(np.full((16, 11), 1, dtype=np.int32)),
        (0, 1): _Room(np.full((16, 11), 2, dtype=np.int32)),
    }

    grid, room_positions = build_global_grid_from_rooms(
        rooms_remapped=rooms,
        room_height=16,
        room_width=11,
    )

    assert grid.shape == (16, 22)
    assert room_positions[(0, 0)] == (0, 0)
    assert room_positions[(0, 1)] == (0, 11)
    assert int(grid[0, 0]) == 1
    assert int(grid[0, 11]) == 2


def test_build_stitched_room_layout_from_rooms_returns_canonical_layout_object():
    class _Room:
        def __init__(self, semantic_grid):
            self.semantic_grid = semantic_grid

    rooms = {
        (0, 0): _Room(np.full((16, 11), 3, dtype=np.int32)),
        (1, 0): _Room(np.full((16, 11), 4, dtype=np.int32)),
    }

    stitched = build_stitched_room_layout_from_rooms(
        rooms_remapped=rooms,
        room_height=16,
        room_width=11,
    )

    assert stitched.dungeon_grid.shape == (32, 11)
    assert stitched.room_offsets[(0, 0)] == (0, 0)
    assert stitched.room_offsets[(1, 0)] == (16, 0)
    assert stitched.layout_map[(0, 0)] == (0, 0, 10, 15)
    assert stitched.layout_map[(1, 0)] == (0, 16, 10, 31)


def test_make_stitched_for_single_room_uses_shared_stitch_canvas():
    room_grid = np.full((16, 11), 5, dtype=np.int32)
    room_grid[7, 5] = 21
    room_grid[8, 5] = 22

    stitched = make_stitched_for_single_room(room_grid, room_pos=(2, 3))

    assert stitched.global_grid.shape == (16, 11)
    assert stitched.room_positions[(2, 3)] == (0, 0)
    assert stitched.start_global == (7, 5)
    assert stitched.triforce_global == (8, 5)


def test_connect_doors_uses_shared_connector_for_one_way_and_reciprocal_boundaries():
    class _Room:
        def __init__(self, doors):
            self.doors = doors

    wall = int(SEMANTIC_PALETTE["WALL"])
    floor = int(SEMANTIC_PALETTE["FLOOR"])
    door_open = int(SEMANTIC_PALETTE["DOOR_OPEN"])
    door_soft = int(SEMANTIC_PALETTE["DOOR_SOFT"])

    grid = np.full((ROOM_HEIGHT, ROOM_WIDTH * 2), wall, dtype=np.int32)
    rooms = {
        (0, 0): _Room({"E": True}),
        (0, 1): _Room({"W": False}),
    }

    connect_doors(
        grid=grid,
        rooms=rooms,
        semantic_palette=SEMANTIC_PALETTE,
        room_height=ROOM_HEIGHT,
        room_width=ROOM_WIDTH,
    )

    shared_rows = np.where(grid[:, ROOM_WIDTH - 1] == door_soft)[0]
    assert len(shared_rows) > 0
    assert np.all(grid[shared_rows, ROOM_WIDTH] == door_open)
    assert np.any(grid[:, ROOM_WIDTH // 2] == floor)


def test_spatial_utils_carve_room_connection_delegates_to_shared_bbox_connector():
    grid = np.full((ROOM_HEIGHT, ROOM_WIDTH * 2), int(SEMANTIC_PALETTE["VOID"]), dtype=np.int32)

    carve_room_connection(
        global_grid=grid,
        src_pos=(0, 0),
        dst_pos=(0, 1),
        edge_data={"edge_type": "locked"},
        has_reverse_edge=True,
    )

    locked = int(SEMANTIC_PALETTE["DOOR_LOCKED"])
    boundary_rows = np.where(grid[:, ROOM_WIDTH - 1] == locked)[0]
    assert len(boundary_rows) > 0
    assert np.all(grid[boundary_rows, ROOM_WIDTH] == locked)


def test_adjacent_bbox_connector_opens_interior_aprons():
    wall = int(SEMANTIC_PALETTE["WALL"])
    floor = int(SEMANTIC_PALETTE["FLOOR"])
    door_open = int(SEMANTIC_PALETTE["DOOR_OPEN"])
    start = int(SEMANTIC_PALETTE["START"])
    start_col = ROOM_WIDTH // 2

    grid = np.full((ROOM_HEIGHT * 2, ROOM_WIDTH), floor, dtype=np.int32)
    grid[ROOM_HEIGHT - 2, :] = wall
    grid[ROOM_HEIGHT + 1, :] = wall
    grid[ROOM_HEIGHT + 1, start_col] = start

    mode = carve_room_connection_between_bboxes(
        grid,
        (0, 0, ROOM_WIDTH - 1, ROOM_HEIGHT - 1),
        (0, ROOM_HEIGHT, ROOM_WIDTH - 1, ROOM_HEIGHT * 2 - 1),
        has_reverse_edge=True,
        fill_tile=int(SEMANTIC_PALETTE["VOID"]),
    )

    assert mode == "adjacent"
    boundary_cols = np.where(grid[ROOM_HEIGHT - 1, :] == door_open)[0]
    assert len(boundary_cols) > 0
    assert np.all(grid[ROOM_HEIGHT, boundary_cols] == door_open)
    assert np.all(grid[ROOM_HEIGHT - 2, boundary_cols] == floor)
    assert int(grid[ROOM_HEIGHT + 1, start_col]) == start
    non_marker_cols = [int(col) for col in boundary_cols if int(col) != start_col]
    assert np.all(grid[ROOM_HEIGHT + 1, non_marker_cols] == floor)


def test_non_adjacent_bbox_connector_walls_off_relaxed_corridor():
    void_id = int(SEMANTIC_PALETTE["VOID"])
    wall_id = int(SEMANTIC_PALETTE["WALL"])
    floor_id = int(SEMANTIC_PALETTE["FLOOR"])

    grid = np.full((24, 40), void_id, dtype=np.int32)
    # Paint two separated room footprints so the connector must route through void.
    grid[4:16, 2:13] = wall_id
    grid[4:16, 24:35] = wall_id

    src_bbox = (2, 4, 12, 15)
    dst_bbox = (24, 4, 34, 15)

    carve_room_connection_between_bboxes(
        grid,
        src_bbox,
        dst_bbox,
        fill_tile=void_id,
    )

    gap_mask = np.zeros_like(grid, dtype=bool)
    gap_mask[:, 13:24] = True
    corridor_floor = np.argwhere((grid == floor_id) & gap_mask)
    corridor_walls = np.argwhere((grid == wall_id) & gap_mask)

    assert len(corridor_floor) > 0
    assert len(corridor_walls) > 0


def test_non_adjacent_connector_rejects_corridor_touching_unrelated_occupancy():
    void_id = int(SEMANTIC_PALETTE["VOID"])
    wall_id = int(SEMANTIC_PALETTE["WALL"])
    floor_id = int(SEMANTIC_PALETTE["FLOOR"])
    grid = np.full((3, 11), void_id, dtype=np.int32)
    grid[:, 0:3] = wall_id
    grid[:, 8:11] = wall_id
    # This belongs to neither endpoint room. A corridor on the only viable
    # center row would have no wall separation from it.
    grid[0, 5] = floor_id
    before = grid.copy()

    mode = carve_room_connection_between_bboxes(
        grid,
        (0, 0, 2, 2),
        (8, 0, 10, 2),
        fill_tile=void_id,
    )

    assert mode is None
    assert np.array_equal(grid, before)


def test_compute_graph_aware_room_slots_handles_duplicate_preferred_positions():
    graph = nx.Graph()
    graph.add_node(0, position=(0, 0, 0))
    graph.add_node(1, position=(1, 0, 0))
    graph.add_node(2, position=(1, 1, 0))
    # Different floor, same row/col preference once z is ignored.
    graph.add_node(3, position=(1, 1, 1))
    graph.add_edges_from(((0, 1), (1, 2), (1, 3)))

    slot_positions = compute_graph_aware_room_slots(graph, [0, 1, 2, 3])

    assert len(set(slot_positions.values())) == 4
    for src, dst in ((0, 1), (1, 2)):
        src_pos = slot_positions[src]
        dst_pos = slot_positions[dst]
        assert abs(src_pos[0] - dst_pos[0]) + abs(src_pos[1] - dst_pos[1]) == 1
    cross_floor_dist = (
        abs(slot_positions[1][0] - slot_positions[3][0])
        + abs(slot_positions[1][1] - slot_positions[3][1])
    )
    assert cross_floor_dist != 1

    metrics = compute_layout_quality_metrics(graph, slot_positions)
    assert metrics["graph_edge_slot_adjacency_rate"] == 1.0
    assert metrics["graph_edge_slot_mean_distance"] == 1.0
    assert metrics["graph_edge_count_evaluated"] == 2.0
    assert metrics["graph_preferred_position_duplicate_rate"] is not None
    assert metrics["graph_preferred_position_duplicate_rate"] > 0.0


def test_relaxed_fallback_is_scoped_to_the_failed_component(monkeypatch):
    import src.pipeline.room_stitching as room_stitching

    graph = nx.Graph()
    graph.add_edges_from(((0, 1), (2, 3)))
    relaxed_calls = []

    def fake_strict(component, adjacency, explicit_pos, **kwargs):
        _ = (adjacency, explicit_pos, kwargs)
        component = list(component)
        if set(component) == {2, 3}:
            raise ValueError("synthetic non-planar component")
        return {0: (0, 0), 1: (0, 1)}

    def fake_relaxed(graph_arg, room_ids, **kwargs):
        _ = (graph_arg, kwargs)
        relaxed_calls.append(tuple(room_ids))
        return {2: (10, 10), 3: (10, 11)}

    monkeypatch.setattr(room_stitching, "solve_component_strict_adjacency", fake_strict)
    monkeypatch.setattr(room_stitching, "compute_relaxed_room_placement", fake_relaxed)

    positions = room_stitching.compute_graph_aware_room_slots(graph, [0, 1, 2, 3])

    assert relaxed_calls == [(2, 3)]
    assert positions[0] == (0, 0)
    assert positions[1] == (0, 1)
    assert abs(positions[2][0] - positions[3][0]) + abs(positions[2][1] - positions[3][1]) == 1


def test_compute_graph_aware_room_slots_uses_tree_fallback_for_cyclic_progression_graph():
    graph = nx.Graph()
    positions = {
        0: (0, 0, 0),
        1: (5, 5, 0),
        2: (2, 2, 0),
        3: (2, 2, 0),
        4: (2, 2, 1),
        5: (4, 2, 1),
        6: (2, 2, 1),
        7: (2, 2, 1),
        8: (3, 5, 0),
        9: (4, 5, 0),
        10: (2, 3, 1),
    }
    labels = {
        0: "START",
        1: "GOAL",
        2: "COMBAT_PUZZLE",
        3: "COMPLEX_PUZZLE",
        4: "STAIRS_UP",
        5: "TUTORIAL_PUZZLE",
        6: "ITEM",
        7: "EMPTY",
        8: "BOSS_DOOR",
        9: "BOSS",
        10: "BIG_KEY",
    }
    for node_id, pos in positions.items():
        graph.add_node(node_id, position=pos, label=labels[node_id], type=labels[node_id])
    graph.add_edges_from(
        (
            (0, 2),
            (0, 5),
            (2, 3),
            (2, 8),
            (3, 4),
            (3, 5),
            (4, 7),
            (5, 6),
            (6, 7),
            (7, 10),
            (8, 9),
            (9, 1),
        )
    )

    slot_positions = compute_graph_aware_room_slots(graph, sorted(graph.nodes()))

    assert abs(slot_positions[0][0] - slot_positions[2][0]) + abs(slot_positions[0][1] - slot_positions[2][1]) == 1
    assert abs(slot_positions[2][0] - slot_positions[8][0]) + abs(slot_positions[2][1] - slot_positions[8][1]) == 1
    assert abs(slot_positions[8][0] - slot_positions[9][0]) + abs(slot_positions[8][1] - slot_positions[9][1]) == 1
    assert len({col for _, col in slot_positions.values()}) >= 3


def test_layout_quality_metrics_do_not_rely_on_exact_graph_slot_matches_for_noisy_coordinates():
    graph = nx.Graph()
    graph.add_node(0, position=(0, 0, 0), label="START", type="START")
    graph.add_node(1, position=(4, 4, 0), label="ITEM", type="ITEM")
    graph.add_node(2, position=(4, 4, 0), label="COMBAT_PUZZLE", type="COMBAT_PUZZLE")
    graph.add_node(3, position=(5, 5, 0), label="GOAL", type="GOAL")
    graph.add_edges_from(((0, 1), (1, 2), (2, 3)))

    slot_positions = {
        0: (0, 0),
        1: (0, 1),
        2: (1, 1),
        3: (1, 2),
    }

    metrics = compute_layout_quality_metrics(graph, slot_positions)

    assert metrics["graph_slot_match_rate"] is not None
    assert metrics["graph_slot_match_rate"] < 1.0
    assert metrics["graph_edge_slot_adjacency_rate"] == 1.0
    assert metrics["graph_edge_slot_mean_excess_distance"] == 0.0
    assert metrics["graph_preferred_position_duplicate_rate"] is not None
    assert metrics["graph_preferred_position_duplicate_rate"] > 0.0


def test_stitched_layout_reports_spatial_and_nonspatial_edge_realization_separately():
    graph = nx.DiGraph()
    graph.add_node("start", position=(0, 0, 0))
    graph.add_node("room", position=(0, 1, 0))
    graph.add_node("upper", position=(0, 1, 1))
    graph.add_edge("start", "room", edge_type="path")
    graph.add_edge("room", "upper", edge_type="stairs")
    rooms = {
        node_id: np.full(
            (ROOM_HEIGHT, ROOM_WIDTH),
            int(SEMANTIC_PALETTE["FLOOR"]),
            dtype=np.int32,
        )
        for node_id in graph.nodes
    }

    stitched = build_stitched_room_layout(rooms, graph)
    metrics = stitched.realization_metrics

    assert metrics["spatial_graph_edge_count"] == 1
    assert metrics["non_spatial_graph_edge_count"] == 1
    assert metrics["non_spatial_graph_edges_intentionally_not_carved"] == 1
    assert metrics["spatial_graph_edges_carved"] == 1
    assert metrics["spatial_graph_edge_carve_rate"] == 1.0


def test_spatial_topology_metrics_detect_lost_cycle_after_partial_carving():
    graph = nx.Graph()
    graph.add_edges_from(
        [
            ("a", "b", {"edge_type": "path"}),
            ("b", "c", {"edge_type": "path"}),
            ("c", "d", {"edge_type": "path"}),
            ("d", "a", {"edge_type": "path"}),
        ]
    )
    slots = {"a": (0, 0), "b": (0, 1), "c": (1, 1), "d": (1, 0)}
    layout = {
        room_id: (idx * ROOM_WIDTH, 0, ((idx + 1) * ROOM_WIDTH) - 1, ROOM_HEIGHT - 1)
        for idx, room_id in enumerate(graph.nodes)
    }

    partial = compute_graph_edge_realization_metrics(
        graph,
        slots,
        layout,
        carve_connections=True,
        carved_edge_modes={("a", "b"): "adjacent", ("b", "c"): "adjacent", ("c", "d"): "adjacent"},
    )
    complete = compute_graph_edge_realization_metrics(
        graph,
        slots,
        layout,
        carve_connections=True,
        carved_edge_modes={tuple(edge): "adjacent" for edge in graph.edges},
    )

    assert partial["spatial_topology_reference_cycle_rank"] == 1
    assert partial["spatial_topology_realized_cycle_rank"] == 0
    assert partial["spatial_topology_cycle_rank_agreement"] == 0.0
    assert partial["spatial_topology_invariant_preservation_score"] < 1.0
    assert partial["spatial_topology_exact_invariants_preserved"] is False
    assert complete["spatial_topology_realized_cycle_rank"] == 1
    assert complete["spatial_topology_invariant_preservation_score"] == 1.0
    assert complete["spatial_topology_exact_invariants_preserved"] is True


def test_fallback_corridor_does_not_claim_a_blocked_connection():
    """A fallback corridor must not partially carve through an occupied room."""
    grid = np.zeros((7, 15), dtype=np.int32)
    src_bbox = (1, 2, 3, 4)
    dst_bbox = (11, 2, 13, 4)
    wall_id = int(SEMANTIC_PALETTE["WALL"])
    grid[:, 7] = wall_id
    original = grid.copy()

    mode = carve_room_connection_between_bboxes(
        grid,
        src_bbox,
        dst_bbox,
        fill_tile=0,
    )

    assert mode is None
    np.testing.assert_array_equal(grid, original)


def test_strict_adjacency_rejects_odd_cycle_immediately():
    from src.pipeline.room_stitching import solve_component_strict_adjacency

    adjacency = {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}
    with pytest.raises(ValueError, match="non-bipartite odd cycle"):
        solve_component_strict_adjacency([0, 1, 2], adjacency, {}, search_budget=50000)


def test_executor_enforce_bipartite_cycles_and_degree_cap():
    from src.generation.evolutionary_director.executor import GraphGrammarExecutor
    from src.generation.grammar import EdgeType, MissionGraph, MissionNode, NodeType

    graph = MissionGraph()
    for nid in range(4):
        graph.add_node(MissionNode(id=nid, node_type=NodeType.EMPTY))
    # Triangle (0-1-2) with a LOCKED progression edge (0->1) and a PATH shortcut (1->2)
    graph.add_edge(0, 1, edge_type=EdgeType.LOCKED)
    graph.add_edge(0, 2, edge_type=EdgeType.PATH)
    graph.add_edge(1, 2, edge_type=EdgeType.PATH)
    graph.add_edge(2, 3, edge_type=EdgeType.PATH)

    executor = GraphGrammarExecutor(seed=42)
    removed = executor._enforce_bipartite_cycles(graph)
    assert removed == 1
    assert any(e.edge_type == EdgeType.LOCKED for e in graph.edges)

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(graph.nodes.keys())
    nx_graph.add_edges_from((e.source, e.target) for e in graph.edges)
    assert nx.is_connected(nx_graph)
    assert nx.is_bipartite(nx_graph)


def test_strict_adjacency_embeds_bipartite_two_cycle_graph_with_noisy_positions():
    from src.pipeline.room_stitching import solve_component_strict_adjacency

    edges = [
        (0, 4), (0, 8),
        (4, 5), (5, 6), (6, 7), (4, 7),
        (7, 8), (1, 2), (1, 3), (0, 1),
    ]
    adjacency = {i: set() for i in range(9)}
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    noisy_pos = {
        0: (0, 0), 1: (5, 5), 2: (5, 6), 3: (6, 5),
        4: (1, -1), 5: (1, -1), 6: (2, -1), 7: (3, -1), 8: (2, 1),
    }
    placement = solve_component_strict_adjacency(
        list(range(9)),
        adjacency,
        noisy_pos,
        search_budget=50000,
    )
    assert len(set(placement.values())) == 9
    for u, v in edges:
        dist = abs(placement[u][0] - placement[v][0]) + abs(placement[u][1] - placement[v][1])
        assert dist == 1


def test_executor_enforce_k23_free_and_strict_stitcher_fast_fail():
    from src.generation.evolutionary_director.executor import GraphGrammarExecutor
    from src.generation.grammar import EdgeType, MissionGraph, MissionNode, NodeType
    from src.pipeline.room_stitching import solve_component_strict_adjacency

    # Raw K_{2,3} between {0, 1} and {2, 3, 4}: bipartite but unembeddable on Z^2.
    adjacency = {
        0: {2, 3, 4},
        1: {2, 3, 4},
        2: {0, 1},
        3: {0, 1},
        4: {0, 1},
    }
    with pytest.raises(ValueError, match="K_\\{2,3\\}"):
        solve_component_strict_adjacency([0, 1, 2, 3, 4], adjacency, {}, search_budget=50000)

    graph = MissionGraph()
    for nid in range(5):
        graph.add_node(MissionNode(id=nid, node_type=NodeType.EMPTY))
    graph.add_edge(0, 2, edge_type=EdgeType.LOCKED)
    graph.add_edge(0, 3, edge_type=EdgeType.PATH)
    graph.add_edge(0, 4, edge_type=EdgeType.PATH)
    graph.add_edge(1, 2, edge_type=EdgeType.PATH)
    graph.add_edge(1, 3, edge_type=EdgeType.PATH)
    graph.add_edge(1, 4, edge_type=EdgeType.SHORTCUT)

    executor = GraphGrammarExecutor(seed=42)
    removed = executor._enforce_k23_free(graph)
    assert removed == 1
    assert any(e.edge_type == EdgeType.LOCKED for e in graph.edges)

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(graph.nodes.keys())
    nx_graph.add_edges_from((e.source, e.target) for e in graph.edges)
    assert nx.is_connected(nx_graph)
    repaired_adj = {n: set(nx_graph.neighbors(n)) for n in nx_graph.nodes()}
    placement = solve_component_strict_adjacency(
        sorted(nx_graph.nodes()),
        repaired_adj,
        {},
        search_budget=50000,
    )
    assert len(set(placement.values())) == 5
    for u, v in nx_graph.edges():
        assert abs(placement[u][0] - placement[v][0]) + abs(placement[u][1] - placement[v][1]) == 1
