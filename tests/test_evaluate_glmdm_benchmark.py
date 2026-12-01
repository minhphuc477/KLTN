import numpy as np

from scripts.evaluate_glmdm_benchmark import (
    aggregate_fold_reports,
    compute_interior_distribution,
    compute_novelty_metrics,
    compute_paired_significance,
    compute_pairwise_diversity,
    evaluate_heldout_stratified_d9,
    evaluate_non_neural_baseline,
    expand_checkpoint_dir_spec,
    jensen_shannon_divergence,
    run_falsification_checks,
    total_variation_distance,
)
from src.core.definitions import SEMANTIC_PALETTE as P


def _make_room(interior_tile: int, extra_block: bool = False) -> np.ndarray:
    grid = np.full((16, 11), int(P["WALL"]), dtype=np.int32)
    grid[2:-2, 2:-2] = int(interior_tile)
    if extra_block:
        grid[5, 5] = int(P["BLOCK"])
    return grid


def test_interior_distribution_js_and_tv_identities():
    room_a = _make_room(int(P["FLOOR"]), extra_block=True)
    room_b = _make_room(int(P["ELEMENT"]), extra_block=False)
    dist_a = compute_interior_distribution([room_a])
    dist_b = compute_interior_distribution([room_b])

    assert dist_a["BLOCK"] > 0.0
    assert dist_a["WALL"] == 0.0
    assert jensen_shannon_divergence(dist_a, dist_a) == 0.0
    assert total_variation_distance(dist_a, dist_a) == 0.0
    assert 0.0 < jensen_shannon_divergence(dist_a, dist_b) <= 1.0
    assert 0.0 < total_variation_distance(dist_a, dist_b) <= 1.0


def test_novelty_metrics_distinguish_exact_memorization_and_novel_rooms():
    train = [_make_room(int(P["FLOOR"]), extra_block=False)]
    mem_room = _make_room(int(P["FLOOR"]), extra_block=False)
    novel_room = _make_room(int(P["FLOOR"]), extra_block=True)

    mem_stats = compute_novelty_metrics([mem_room], train)
    assert mem_stats["train_exact_match_rate"] == 1.0
    assert mem_stats["mean_min_hamming_to_train"] == 0.0

    nov_stats = compute_novelty_metrics([novel_room], train)
    assert nov_stats["train_exact_match_rate"] == 0.0
    assert nov_stats["train_v4_match_rate"] == 0.0
    assert nov_stats["mean_min_hamming_to_train"] > 0.0


def test_aggregate_fold_reports_computes_mean_and_std():
    f0 = {"arms": [{"arm": "G-LG", "repair_rate": 0.1, "js_div_raw_vs_vglc": 0.04}]}
    f1 = {"arms": [{"arm": "G-LG", "repair_rate": 0.3, "js_div_raw_vs_vglc": 0.06}]}

    agg = aggregate_fold_reports([f0, f1])
    assert agg["num_folds"] == 2
    assert np.isclose(agg["arms"]["G-LG"]["repair_rate"]["mean"], 0.2)
    assert np.isclose(agg["arms"]["G-LG"]["repair_rate"]["std"], np.sqrt(0.02))
    assert agg["arms"]["G-LG"]["js_div_raw_vs_vglc"]["n"] == 2


def test_expand_checkpoint_dir_spec_finds_available_checkpoints(tmp_path):
    (tmp_path / "masked_room_best.pth").write_bytes(b"a")
    (tmp_path / "masked_room_best_rare_recall.pth").write_bytes(b"b")
    specs = expand_checkpoint_dir_spec(f"G-LG=configs/glmdm_canonical.yaml={tmp_path}")
    assert [name for name, _, _ in specs] == ["G-LG:best", "G-LG:best_rare_recall"]


def test_run_falsification_checks_flags_collapse_memorization_and_pairs_orders():
    vglc_dist = {"FLOOR": 0.81, "BLOCK": 0.086, "ELEMENT": 0.06, "ELEMENT_FLOOR": 0.02, "ENEMY": 0.02, "WALL": 0.0, "OTHER": 0.004}
    arm_results = [
        {
            "arm": "baseline:empty_floor",
            "is_baseline": True,
            "raw_rooms_with_block_rate": 0.0,
            "raw_interior_distribution": {"BLOCK": 0.0},
            "js_div_raw_vs_vglc": 0.14,
        },
        {
            "arm": "G-LG@random",
            "unmask_order": "random",
            "checkpoint_path": "ckpt_a.pth",
            "raw_rooms_with_block_rate": 0.45,
            "raw_interior_distribution": {"BLOCK": 0.08},
            "js_div_raw_vs_vglc": 0.03,
            "train_v4_match_rate": 0.10,
            "mean_min_hamming_to_train": 0.20,
            "repair_rate": 0.20,
            "repair_distribution_shift_js": 0.01,
        },
        {
            "arm": "G-LG@confidence",
            "unmask_order": "confidence",
            "checkpoint_path": "ckpt_a.pth",
            "raw_rooms_with_block_rate": 0.05,
            "raw_interior_distribution": {"BLOCK": 0.005},
            "js_div_raw_vs_vglc": 0.16,
            "train_v4_match_rate": 0.90,
            "mean_min_hamming_to_train": 0.01,
            "repair_rate": 0.65,
            "repair_distribution_shift_js": 0.08,
        },
    ]
    checks = run_falsification_checks(arm_results, vglc_dist)
    assert checks["H20_floor_shortcut_collapse"]["passed"] is False
    assert [x["arm"] for x in checks["H20_floor_shortcut_collapse"]["flagged_arms"]] == ["G-LG@confidence"]
    assert checks["H10_memorization_alarm"]["passed"] is False
    assert checks["H40_repair_dominance"]["passed"] is False
    assert checks["H40_beats_empty_floor_baseline"]["passed"] is False
    assert checks["H40_beats_empty_floor_baseline"]["per_arm"]["G-LG@random"]["passed"] is True
    assert checks["H40_beats_empty_floor_baseline"]["per_arm"]["G-LG@confidence"]["passed"] is False
    pair = checks["H30_unmask_order_delta"]["paired_arms"]["G-LG"]
    assert np.isclose(pair["block_rate_random_minus_confidence"], 0.40)


def test_evaluate_non_neural_baseline_smoke():
    train_rooms = [_make_room(int(P["FLOOR"]), extra_block=True)]
    vglc_dist = compute_interior_distribution(train_rooms)

    empty_res = evaluate_non_neural_baseline(
        "empty_floor",
        seeds=[42],
        num_rooms=5,
        train_rooms=train_rooms,
        vglc_dist=vglc_dist,
        topology_population_size=6,
        topology_generations=4,
    )
    assert empty_res["arm"] == "baseline:empty_floor"
    assert empty_res["raw_rooms_with_block_rate"] == 0.0
    assert empty_res["num_rooms"] > 0

    tmpl_res = evaluate_non_neural_baseline(
        "vglc_template",
        seeds=[42],
        num_rooms=5,
        train_rooms=train_rooms,
        vglc_dist=vglc_dist,
        topology_population_size=6,
        topology_generations=4,
    )
    assert tmpl_res["arm"] == "baseline:vglc_template"
    assert tmpl_res["raw_rooms_with_block_rate"] == 1.0

    rand_res = evaluate_non_neural_baseline(
        "random_marginal",
        seeds=[42],
        num_rooms=5,
        train_rooms=train_rooms,
        vglc_dist=vglc_dist,
        topology_population_size=6,
        topology_generations=4,
    )
    assert rand_res["arm"] == "baseline:random_marginal"
    assert rand_res["num_rooms"] > 0

    wfc_res = evaluate_non_neural_baseline(
        "wfc",
        seeds=[42],
        num_rooms=5,
        train_rooms=train_rooms,
        vglc_dist=vglc_dist,
        topology_population_size=6,
        topology_generations=4,
    )
    assert wfc_res["arm"] == "baseline:wfc"
    assert wfc_res["num_rooms"] > 0


def test_pairwise_diversity_and_paired_significance():
    room_a = _make_room(int(P["FLOOR"]), extra_block=False)
    room_b = _make_room(int(P["FLOOR"]), extra_block=True)

    same_div = compute_pairwise_diversity([room_a, room_a])
    assert same_div["pairwise_hamming_diversity_mean"] == 0.0
    assert same_div["pairwise_hamming_diversity_pass_rate"] == 0.0

    diff_div = compute_pairwise_diversity([room_a, room_b], diversity_threshold=0.01)
    assert diff_div["pairwise_hamming_diversity_mean"] > 0.0
    assert diff_div["pairwise_hamming_diversity_pass_rate"] == 1.0

    arms = [
        {
            "arm": "arm_a",
            "per_seed_metrics": [
                {"seed": 1, "repair_rate": 0.1, "tiles_repaired_mean": 0.2, "raw_door_connectivity_rate": 0.9, "js_div_raw_vs_vglc": 0.03, "raw_rooms_with_block_rate": 0.5, "pairwise_hamming_diversity_mean": 0.2},
                {"seed": 2, "repair_rate": 0.2, "tiles_repaired_mean": 0.3, "raw_door_connectivity_rate": 0.85, "js_div_raw_vs_vglc": 0.04, "raw_rooms_with_block_rate": 0.45, "pairwise_hamming_diversity_mean": 0.22},
                {"seed": 3, "repair_rate": 0.15, "tiles_repaired_mean": 0.25, "raw_door_connectivity_rate": 0.88, "js_div_raw_vs_vglc": 0.035, "raw_rooms_with_block_rate": 0.48, "pairwise_hamming_diversity_mean": 0.21},
            ],
        },
        {
            "arm": "arm_b",
            "per_seed_metrics": [
                {"seed": 1, "repair_rate": 0.4, "tiles_repaired_mean": 0.9, "raw_door_connectivity_rate": 0.6, "js_div_raw_vs_vglc": 0.09, "raw_rooms_with_block_rate": 0.2, "pairwise_hamming_diversity_mean": 0.1},
                {"seed": 2, "repair_rate": 0.5, "tiles_repaired_mean": 1.1, "raw_door_connectivity_rate": 0.55, "js_div_raw_vs_vglc": 0.10, "raw_rooms_with_block_rate": 0.15, "pairwise_hamming_diversity_mean": 0.12},
                {"seed": 3, "repair_rate": 0.45, "tiles_repaired_mean": 1.0, "raw_door_connectivity_rate": 0.58, "js_div_raw_vs_vglc": 0.095, "raw_rooms_with_block_rate": 0.18, "pairwise_hamming_diversity_mean": 0.11},
            ],
        },
    ]
    sig = compute_paired_significance(arms, n_boot=200, seed=42)
    entry = sig["repair_rate"][0]
    assert entry["n_pairs"] == 3
    assert entry["ci95_low"] <= entry["mean_diff"] <= entry["ci95_high"]
    assert 0.0 <= entry["p_raw"] <= entry["p_holm"] <= 1.0


def test_evaluate_heldout_stratified_d9_smoke():
    from scripts.evaluate_glmdm_benchmark import _load_vglc_train_reference

    train_rooms, _ = _load_vglc_train_reference()
    d9_res = evaluate_heldout_stratified_d9(
        train_rooms=train_rooms,
        baseline_name="empty_floor",
        seed=42,
    )
    assert d9_res["all"]["n_rooms"] == 101
    assert d9_res["seen_template"]["n_rooms"] == 95
    assert d9_res["unseen_template"]["n_rooms"] == 6
