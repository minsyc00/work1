from __future__ import annotations

import unittest

import numpy as np

from paper1.fusion_config import USVSurveyConfig
from paper1.paper2_candidate_patterns import (
    HandoffState,
    _build_intracell_connector,
    _coverage_polyline_from_strips,
    _coverage_turn_radius_limit,
    _generate_paper_segments,
    _maybe_smooth_coverage_path,
    _ordered_oriented_segments,
    _paper_strip_boundaries_eq28_eq29,
    _SweepStrip,
    generate_candidate_patterns_mvp,
)
from paper1.polygon_cells import ConvexCell


def _point_in_convex_polygon(point: np.ndarray, vertices: np.ndarray, *, tol: float = 1e-9) -> bool:
    p = np.asarray(point, dtype=float).reshape(2)
    pts = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 3:
        return False
    signs = []
    for i in range(pts.shape[0]):
        a = pts[i]
        b = pts[(i + 1) % pts.shape[0]]
        cross = float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
        if abs(cross) <= tol:
            continue
        signs.append(np.sign(cross))
    if not signs:
        return True
    return bool(all(s >= 0.0 for s in signs) or all(s <= 0.0 for s in signs))


class TestPaper2CandidatePatterns(unittest.TestCase):
    def test_eq28_eq29_strip_boundaries(self) -> None:
        bounds = _paper_strip_boundaries_eq28_eq29(0.0, 10.0, 4.0)
        widths = np.diff(bounds)
        self.assertEqual(bounds.shape[0], 4)
        self.assertTrue(np.allclose(widths, np.array([3.5, 3.0, 3.5]), atol=1e-9))
        self.assertTrue(np.all(widths <= 4.0 + 1e-9))

    def test_segments_inset_by_half_window_length_on_rectangle(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 4.0, 2.0)
        self.assertEqual(len(strips), 2)
        for strip in strips:
            raw = np.asarray(strip.raw_segment, dtype=float)
            seg = np.asarray(strip.path_segment, dtype=float)
            self.assertAlmostEqual(float(seg[0, 0] - raw[0, 0]), 1.0, places=7)
            self.assertAlmostEqual(float(raw[1, 0] - seg[1, 0]), 1.0, places=7)
            self.assertAlmostEqual(float(strip.turn_inset), 1.0, places=7)

    def test_trapezoid_generates_four_patterns_per_los_pair(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [8.0, 6.0],
                    [2.0, 6.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=3.0,
            window_length_l=2.0,
            turn_radius_min=None,
        )
        patterns = generate_candidate_patterns_mvp(cell, cfg)
        self.assertEqual(len(cell.support_directions), 3)
        self.assertEqual(len(patterns), 12)

    def test_intracell_dubins_radius_is_capped_by_inset_and_bridge(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 4.0, 2.0)
        self.assertEqual(len(strips), 2)
        oriented = _ordered_oriented_segments(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        self.assertAlmostEqual(_coverage_turn_radius_limit(oriented), 1.0, places=7)

    def test_intracell_dubins_smooths_switchback_inside_polygon(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 4.0, 2.0)
        raw = _coverage_polyline_from_strips(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=4.0,
            window_length_l=2.0,
            turn_radius_min=0.6,
        )
        oriented = _ordered_oriented_segments(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        smooth = _maybe_smooth_coverage_path(
            raw,
            oriented_segments=oriented,
            survey_cfg=cfg,
            sample_ds=0.2,
        )
        self.assertGreater(smooth.shape[0], raw.shape[0])
        for p in np.asarray(smooth, dtype=float):
            self.assertTrue(_point_in_convex_polygon(p, cell.vertices), msg=f"point={p}")

    def test_intracell_smoothing_uses_resolved_turn_radius_when_explicit_radius_missing(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 1.0, 2.0)
        raw = _coverage_polyline_from_strips(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=None,
        )
        oriented = _ordered_oriented_segments(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        smooth = _maybe_smooth_coverage_path(
            raw,
            oriented_segments=oriented,
            survey_cfg=cfg,
            sample_ds=0.25,
        )
        self.assertGreater(smooth.shape[0], raw.shape[0])
        for p in np.asarray(smooth, dtype=float):
            self.assertTrue(_point_in_convex_polygon(p, cell.vertices), msg=f"point={p}")

    def test_intracell_dubins_prefers_semicircle_like_uturn_when_feasible(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 1.0, 2.0)
        raw = _coverage_polyline_from_strips(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=0.2,
        )
        oriented = _ordered_oriented_segments(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        smooth = _maybe_smooth_coverage_path(
            raw,
            oriented_segments=oriented,
            survey_cfg=cfg,
            sample_ds=0.25,
        )
        raw_len = float(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=1)))
        smooth_len = float(np.sum(np.linalg.norm(np.diff(smooth, axis=0), axis=1)))
        self.assertAlmostEqual(_coverage_turn_radius_limit(oriented), 0.5, places=7)
        self.assertGreater(smooth.shape[0], raw.shape[0] + 20)
        self.assertGreater(smooth_len, raw_len + 1.0)
        for p in np.asarray(smooth, dtype=float):
            self.assertTrue(_point_in_convex_polygon(p, cell.vertices), msg=f"point={p}")

    def test_intracell_connector_is_exact_semicircle_when_possible(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 1.0, 2.0)
        oriented = _ordered_oriented_segments(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=0.2,
        )
        conn = _build_intracell_connector(
            oriented[0][0],
            oriented[0][1],
            oriented[1][0],
            oriented[1][1],
            survey_cfg=cfg,
            sample_ds=0.25,
            prefer_semicircle_first=True,
        )
        center = np.array([11.0, 1.0], dtype=float)
        radii = np.linalg.norm(np.asarray(conn, dtype=float) - center[None, :], axis=1)
        self.assertGreater(conn.shape[0], 20)
        self.assertTrue(np.allclose(radii, 0.5, atol=2e-2))

    def test_two_strip_strict_turn_adapts_radius_instead_of_falling_back_to_straight(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 1.0, 2.0)
        oriented = _ordered_oriented_segments(
            strips,
            reverse_order=False,
            start_forward=True,
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=5.0,
        )
        conn = _build_intracell_connector(
            oriented[0][0],
            oriented[0][1],
            oriented[1][0],
            oriented[1][1],
            survey_cfg=cfg,
            sample_ds=0.25,
            strict_intracell_turns=True,
            prefer_semicircle_first=True,
        )
        center = np.array([11.0, 1.0], dtype=float)
        radii = np.linalg.norm(np.asarray(conn, dtype=float) - center[None, :], axis=1)
        self.assertGreater(conn.shape[0], 20)
        self.assertTrue(np.allclose(radii, 0.5, atol=2e-2))

    def test_strict_intracell_turn_returns_infeasible_when_no_curve_can_fit(self) -> None:
        cur_seg = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
        nxt_seg = np.array([[1.5, 0.5], [0.5, 0.5]], dtype=float)
        strip = _SweepStrip(
            lower_offset=0.0,
            upper_offset=1.0,
            center_offset=0.5,
            raw_segment=cur_seg.copy(),
            path_segment=cur_seg.copy(),
            raw_length=1.0,
            turn_inset=0.0,
        )
        nxt_strip = _SweepStrip(
            lower_offset=1.0,
            upper_offset=2.0,
            center_offset=1.5,
            raw_segment=nxt_seg.copy(),
            path_segment=nxt_seg.copy(),
            raw_length=1.0,
            turn_inset=0.0,
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=0.4,
        )
        conn = _build_intracell_connector(
            cur_seg,
            strip,
            nxt_seg,
            nxt_strip,
            survey_cfg=cfg,
            sample_ds=0.25,
            strict_intracell_turns=True,
            prefer_semicircle_first=True,
        )
        self.assertEqual(conn.shape[0], 0)

    def test_semicircle_uturns_do_not_add_entry_or_exit_loops(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=0.2,
        )
        strips = _generate_paper_segments(cell, np.array([1.0, 0.0], dtype=float), 1.0, 2.0)
        for reverse_order, start_forward in (
            (False, True),
            (False, False),
            (True, True),
            (True, False),
        ):
            oriented = _ordered_oriented_segments(
                strips,
                reverse_order=reverse_order,
                start_forward=start_forward,
            )
            raw = _coverage_polyline_from_strips(
                strips,
                reverse_order=reverse_order,
                start_forward=start_forward,
            )
            path = _maybe_smooth_coverage_path(
                raw,
                oriented_segments=oriented,
                survey_cfg=cfg,
                sample_ds=0.25,
            )
            first_seg = np.asarray(oriented[0][0], dtype=float)
            last_seg = np.asarray(oriented[-1][0], dtype=float)

            self.assertTrue(np.allclose(path[0], first_seg[0], atol=1e-9))
            self.assertTrue(np.allclose(path[1], first_seg[1], atol=1e-9))
            self.assertTrue(np.allclose(path[-2], last_seg[0], atol=1e-9))
            self.assertTrue(np.allclose(path[-1], last_seg[1], atol=1e-9))

    def test_generated_paths_stay_inside_convex_polygon(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [8.0, 6.0],
                    [2.0, 6.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=0.5,
            swath_width_b=3.0,
            window_length_l=2.0,
            turn_radius_min=None,
        )
        patterns = generate_candidate_patterns_mvp(cell, cfg)
        self.assertGreater(len(patterns), 0)
        for pat in patterns:
            for p in np.asarray(pat.coverage_path, dtype=float):
                self.assertTrue(_point_in_convex_polygon(p, cell.vertices), msg=f"point={p} pattern={pat.pattern_id}")

    def test_endpoint_relaxed_patterns_add_distinct_entry_exit_variants(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=1.0,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=1.0,
        )
        base = generate_candidate_patterns_mvp(
            cell,
            cfg,
            strict_intracell_turns=True,
            endpoint_relaxed_patterns=False,
        )
        relaxed = generate_candidate_patterns_mvp(
            cell,
            cfg,
            strict_intracell_turns=True,
            endpoint_relaxed_patterns=True,
        )
        self.assertGreaterEqual(len(relaxed), len(base))
        self.assertTrue(any(p.variant_kind != "base" for p in relaxed))
        combined_sigs = {
            (
                tuple(round(float(v), 6) for v in np.asarray(p.coverage_path, dtype=float).reshape(-1)),
                round(float(p.entry_point[0]), 6),
                round(float(p.entry_point[1]), 6),
                round(float(p.entry_heading), 6),
                round(float(p.exit_point[0]), 6),
                round(float(p.exit_point[1]), 6),
                round(float(p.exit_heading), 6),
            )
            for p in relaxed
        }
        self.assertEqual(len(combined_sigs), len(relaxed))

    def test_handoff_windows_are_generated_and_do_not_overlap(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [12.0, 0.0],
                    [12.0, 6.0],
                    [0.0, 6.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=1.0,
            swath_width_b=1.0,
            window_length_l=2.0,
            turn_radius_min=1.0,
        )
        patterns = generate_candidate_patterns_mvp(
            cell,
            cfg,
            strict_intracell_turns=True,
            endpoint_relaxed_patterns=True,
            handoff_window_enabled=True,
            handoff_samples_per_side=3,
            handoff_max_trim_radius_scale=1.0,
        )
        self.assertGreater(len(patterns), 0)
        for pat in patterns:
            self.assertGreaterEqual(len(pat.entry_handoff_states), 1)
            self.assertGreaterEqual(len(pat.exit_handoff_states), 1)
            self.assertTrue(all(isinstance(state, HandoffState) for state in pat.entry_handoff_states))
            self.assertTrue(all(isinstance(state, HandoffState) for state in pat.exit_handoff_states))
            max_entry_idx = max(int(state.path_index) for state in pat.entry_handoff_states)
            min_exit_idx = min(int(state.path_index) for state in pat.exit_handoff_states)
            self.assertLess(max_entry_idx, min_exit_idx)

    def test_single_long_strip_generates_nonzero_handoff_states(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [2.0, 0.0],
                    [2.0, 8.0],
                    [0.0, 8.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=1.0,
            swath_width_b=2.0,
            window_length_l=1.0,
            turn_radius_min=1.0,
        )
        patterns = generate_candidate_patterns_mvp(
            cell,
            cfg,
            strict_intracell_turns=True,
            endpoint_relaxed_patterns=False,
            handoff_window_enabled=True,
            handoff_samples_per_side=3,
            handoff_max_trim_radius_scale=1.0,
        )
        self.assertGreater(len(patterns), 0)
        self.assertTrue(any(any(float(state.trim_distance_m) > 1e-9 for state in pat.entry_handoff_states) for pat in patterns))
        self.assertTrue(any(any(float(state.trim_distance_m) > 1e-9 for state in pat.exit_handoff_states) for pat in patterns))

    def test_degenerate_inset_strips_still_generate_nonzero_handoff_states(self) -> None:
        cell = ConvexCell.from_vertices(
            0,
            np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 7.0],
                    [0.0, 7.0],
                ],
                dtype=float,
            ),
        )
        cfg = USVSurveyConfig(
            alpha_v=1.0,
            alpha_w=1.0,
            swath_width_b=1.0,
            window_length_l=1.0,
            turn_radius_min=1.0,
        )
        patterns = generate_candidate_patterns_mvp(
            cell,
            cfg,
            strict_intracell_turns=True,
            endpoint_relaxed_patterns=False,
            handoff_window_enabled=True,
            handoff_samples_per_side=3,
            handoff_max_trim_radius_scale=1.0,
        )
        self.assertGreater(len(patterns), 0)
        self.assertTrue(any(len(pat.entry_handoff_states) > 1 for pat in patterns))
        self.assertTrue(any(len(pat.exit_handoff_states) > 1 for pat in patterns))


if __name__ == "__main__":
    unittest.main()
