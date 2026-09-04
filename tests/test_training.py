import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import (
    PresetArgumentParser,
    analyzer_view_box,
    analyzer_view_weight,
    build_rate_dual_initial_weights,
    build_qp_lambda_map,
    build_rate_weight,
    checkpoint_qp_grid,
    clean_feature_layers,
    compression_loss,
    dual_mask_weights,
    initialize_dual_rate_state,
    initialize_rate_dual_state,
    masked_mse,
    masked_total_variation,
    parse_args,
    qp_setting,
    require_feasible_rate_dual_result,
    run_epoch,
    should_save_primary_checkpoint,
    smoothed_selection_metric,
    update_rate_dual_state,
    update_rate_dual_proxy_guard,
    update_dual_rate_state,
    validation_bpp_ratios,
    validation_qp_grid,
    validation_task_bd_rate,
    validate_rate_dual_checkpoint_metric,
    validate_rate_dual_resume_state,
    weighted_yuv,
)

PRESET_DIR = Path(__file__).resolve().parents[1] / "presets"


def test_hybrid_distortion_combines_processed_and_reconstructed_mse():
    source = torch.zeros(1, 1, 3, 2, 2)
    processed = torch.full_like(source, 0.5)
    reconstruction = torch.ones_like(source)
    bpp = torch.tensor([0.2])
    rd, distortion, reconstruction_mse, processed_mse, rate = compression_loss(
        source,
        processed,
        reconstruction,
        bpp,
        alpha=10.0,
        rate_lambda=0.05,
        reconstruction_weight=0.25,
    )
    assert reconstruction_mse == pytest.approx(1.0)
    assert processed_mse == pytest.approx(0.25)
    assert distortion == pytest.approx(0.4375)
    assert rate == pytest.approx(0.2)
    assert rd == pytest.approx(4.475)


def test_build_qp_lambda_map_expands_scalar():
    assert build_qp_lambda_map([30, 35, 40, 45], [0.05]) == {
        30: 0.05,
        35: 0.05,
        40: 0.05,
        45: 0.05,
    }


def test_build_qp_lambda_map_accepts_per_qp_values():
    assert build_qp_lambda_map(
        [30, 35, 40, 45], [0.048, 0.151, 0.386, 0.576]
    ) == {30: 0.048, 35: 0.151, 40: 0.386, 45: 0.576}


def test_build_qp_lambda_map_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="one value per"):
        build_qp_lambda_map([30, 35, 40, 45], [0.05, 0.1])


def test_dual_mask_weights_are_qp_specific_and_warm_up():
    state = initialize_dual_rate_state([30, 45], initial_weight=2.0)
    state["log_w_mask_by_qp"][45] = torch.log(torch.tensor(4.0)).item()
    assert dual_mask_weights(state, [30, 45], epoch=1, warmup_epochs=2) == pytest.approx(
        {30: 1.0, 45: 2.0}
    )
    assert dual_mask_weights(state, [30, 45], epoch=2, warmup_epochs=2) == pytest.approx(
        {30: 2.0, 45: 4.0}
    )


def test_dual_update_increases_and_decreases_independent_qp_weights():
    state = initialize_dual_rate_state([30, 45], initial_weight=1.0)
    weights = update_dual_rate_state(
        state,
        {30: 1.05, 45: 0.90},
        target_ratio=0.98,
        kappa=3.0,
        ema_beta=0.8,
        minimum_weight=0.5,
        maximum_weight=2.0,
    )
    assert weights[30] > 1.0
    assert weights[45] < 1.0
    assert state["ema_ratio_by_qp"] == {30: 1.05, 45: 0.90}


def test_dual_update_clamps_weights_and_uses_ema():
    state = initialize_dual_rate_state([30], initial_weight=1.0)
    state["ema_ratio_by_qp"][30] = 1.0
    weights = update_dual_rate_state(
        state,
        {30: 10.0},
        target_ratio=0.5,
        kappa=100.0,
        ema_beta=0.5,
        minimum_weight=0.25,
        maximum_weight=2.0,
    )
    assert weights[30] == pytest.approx(2.0)
    assert state["ema_ratio_by_qp"][30] == pytest.approx(5.5)


def test_validation_bpp_ratios_reports_per_qp_and_ratio_of_means():
    anchor = {"qp30_bpp": 0.4, "qp45_bpp": 0.1}
    proposed = {"qp30_bpp": 0.36, "qp45_bpp": 0.08}
    ratios, mean_ratio = validation_bpp_ratios(anchor, proposed, [30, 45])
    assert ratios == pytest.approx({30: 0.9, 45: 0.8})
    assert mean_ratio == pytest.approx(0.88)


def test_rate_dual_initial_weights_reproduce_legacy_raw_bpp_coefficient():
    anchors = {30: 0.335706, 45: 0.071014}
    weights = build_rate_dual_initial_weights(
        [30, 45], anchors, alpha=10.0, parity_lambda=0.05
    )
    assert weights[30] / anchors[30] == pytest.approx(0.5)
    assert weights[45] / anchors[45] == pytest.approx(0.5)


def test_versioned_rate_dual_state_updates_and_rejects_target_mismatch():
    state = initialize_rate_dual_state(
        {30: 0.1, 45: 0.05},
        start_epoch=1,
        target_ratio=0.98,
        codec="h264",
        train_codec_source="proxy",
        kappa=3.0,
        ema_beta=0.8,
        minimum_weight=0.0001,
        maximum_weight=10.0,
    )
    validate_rate_dual_resume_state(
        state,
        initial_weights={30: 0.1, 45: 0.05},
        codec_qps=[30, 45],
        target_ratio=0.98,
        codec="h264",
        train_codec_source="proxy",
        kappa=3.0,
        ema_beta=0.8,
        minimum_weight=0.0001,
        maximum_weight=10.0,
    )
    weights = update_rate_dual_state(
        state,
        {30: 1.1, 45: 0.9},
        target_ratio=0.98,
        kappa=3.0,
        ema_beta=0.8,
        minimum_weight=0.0001,
        maximum_weight=10.0,
    )
    assert weights[30] > 0.1
    assert weights[45] < 0.05
    with pytest.raises(ValueError, match="target BPP ratio"):
        validate_rate_dual_resume_state(
            state,
            initial_weights={30: 0.1, 45: 0.05},
            codec_qps=[30, 45],
            target_ratio=0.95,
            codec="h264",
            train_codec_source="proxy",
            kappa=3.0,
            ema_beta=0.8,
            minimum_weight=0.0001,
            maximum_weight=10.0,
        )
    with pytest.raises(ValueError, match="max_proxy_underestimate_percent"):
        validate_rate_dual_resume_state(
            state,
            initial_weights={30: 0.1, 45: 0.05},
            codec_qps=[30, 45],
            target_ratio=0.98,
            codec="h264",
            train_codec_source="proxy",
            kappa=3.0,
            ema_beta=0.8,
            minimum_weight=0.0001,
            maximum_weight=10.0,
            max_proxy_underestimate_percent=5.0,
        )


def test_rate_dual_proxy_guard_aborts_after_consecutive_underestimation():
    state = initialize_rate_dual_state(
        {30: 0.1, 45: 0.05},
        start_epoch=1,
        target_ratio=0.98,
        codec="h264",
        train_codec_source="proxy",
        kappa=3.0,
        ema_beta=0.8,
        minimum_weight=0.0001,
        maximum_weight=10.0,
        max_proxy_underestimate_percent=10.0,
        proxy_guard_patience=2,
    )
    bad_qps, abort = update_rate_dual_proxy_guard(
        state,
        {30: 1.1, 45: 1.1},
        {30: -12.0, 45: -2.0},
        maximum_allowed_ratio=1.0,
        max_underestimate_percent=10.0,
        patience=2,
    )
    assert bad_qps == [30]
    assert not abort
    assert state["proxy_guard_streak"] == 1

    bad_qps, abort = update_rate_dual_proxy_guard(
        state,
        {30: 1.1, 45: 1.1},
        {30: -15.0, 45: -11.0},
        maximum_allowed_ratio=1.0,
        max_underestimate_percent=10.0,
        patience=2,
    )
    assert bad_qps == [30, 45]
    assert abort
    assert state["proxy_guard_streak"] == 2


def test_rate_dual_proxy_guard_resets_after_safe_epoch():
    state = {"proxy_guard_streak": 3}
    bad_qps, abort = update_rate_dual_proxy_guard(
        state,
        {30: 0.9},
        {30: -9.9},
        maximum_allowed_ratio=1.0,
        max_underestimate_percent=10.0,
        patience=1,
    )
    assert bad_qps == []
    assert not abort
    assert state["proxy_guard_streak"] == 0


def test_rate_dual_proxy_guard_allows_underestimation_when_real_rate_is_feasible():
    state = {"proxy_guard_streak": 0}
    bad_qps, abort = update_rate_dual_proxy_guard(
        state,
        {30: 0.95},
        {30: -20.0},
        maximum_allowed_ratio=1.0,
        max_underestimate_percent=10.0,
        patience=1,
    )
    assert bad_qps == []
    assert not abort


def test_rate_dual_primary_checkpoint_requires_feasibility():
    assert not should_save_primary_checkpoint(
        True,
        rate_dual_enabled=True,
        new_best_feasible=False,
    )
    assert should_save_primary_checkpoint(
        False,
        rate_dual_enabled=True,
        new_best_feasible=True,
    )
    assert should_save_primary_checkpoint(
        True,
        rate_dual_enabled=False,
        new_best_feasible=False,
    )


def test_rate_dual_completion_rejects_missing_feasible_checkpoint():
    with pytest.raises(RuntimeError, match="without a feasible checkpoint"):
        require_feasible_rate_dual_result(True, float("inf"))
    require_feasible_rate_dual_result(True, -1.0)
    require_feasible_rate_dual_result(False, float("inf"))


def test_rate_dual_rejects_non_task_primary_metric():
    with pytest.raises(ValueError, match="requires --checkpoint-metric task_bd_rate"):
        validate_rate_dual_checkpoint_metric(True, "top1")
    validate_rate_dual_checkpoint_metric(True, "task_bd_rate")
    validate_rate_dual_checkpoint_metric(False, "top1")


class _RecordingPreprocessor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_qps: list[int] = []

    def forward(self, clips: torch.Tensor, qp: int) -> torch.Tensor:
        self.seen_qps.append(qp)
        return clips


class _ValidationCodec(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qp = 30

    def set_qp(self, qp: int) -> None:
        self.qp = qp

    def forward(
        self, clips: torch.Tensor, *, codec_source: str = "real"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del codec_source
        bpp = torch.full((clips.shape[0],), self.qp / 100.0, device=clips.device)
        return clips, bpp


class _Analyzer(nn.Module):
    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        return torch.zeros((clips.shape[0], 5), device=clips.device)


class _FeatureAnalyzer(nn.Module):
    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        score = clips.mean(dim=(1, 2, 3, 4), keepdim=False)
        return torch.stack((score, -score, score * 0, score * 0, score * 0), dim=1)

    def forward_with_features(
        self, clips: torch.Tensor, layers: list[str]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert layers == ["layer4"]
        features = clips.permute(0, 2, 1, 3, 4)
        return self.forward(clips), {"layer4": features}


def test_validation_runs_every_clip_at_every_qp():
    clips = torch.rand(2, 2, 3, 8, 8)
    labels = torch.zeros(2, dtype=torch.long)
    loader = DataLoader(TensorDataset(clips, labels), batch_size=1, shuffle=False)
    preprocessor = _RecordingPreprocessor()
    args = SimpleNamespace(
        amp=False,
        codec_qps=[30, 45],
        alpha=10.0,
        qp_to_rate_lambda={30: 0.05, 45: 0.1},
        accumulation_steps=1,
        clip_grad=1.0,
    )

    metrics = run_epoch(
        loader,
        preprocessor,
        _ValidationCodec(),
        _Analyzer(),
        args,
        torch.device("cpu"),
    )

    assert preprocessor.seen_qps == [30, 45, 30, 45]
    assert metrics["bpp"] == pytest.approx(0.375)
    assert metrics["qp30_bpp"] == pytest.approx(0.30)
    assert metrics["qp45_bpp"] == pytest.approx(0.45)
    assert "qp30_top1" in metrics
    assert "qp45_top1" in metrics


def test_validation_task_bd_rate_uses_top1_and_bpp_curves():
    qps = [30, 35, 40, 45]
    anchor = {}
    proposed = {}
    for qp, bpp, top1 in zip(qps, [0.4, 0.3, 0.2, 0.1], [0.7, 0.6, 0.5, 0.4]):
        anchor[f"qp{qp}_bpp"] = bpp
        anchor[f"qp{qp}_top1"] = top1
        proposed[f"qp{qp}_bpp"] = 0.8 * bpp
        proposed[f"qp{qp}_top1"] = top1
    assert validation_task_bd_rate(anchor, proposed, qps) == pytest.approx(
        -20.0, abs=1e-6
    )


def test_validation_logs_clean_kd_and_feature_terms():
    clips = torch.rand(2, 2, 3, 8, 8)
    labels = torch.zeros(2, dtype=torch.long)
    loader = DataLoader(TensorDataset(clips, labels), batch_size=2, shuffle=False)
    args = SimpleNamespace(
        amp=False,
        codec_qps=[30],
        alpha=10.0,
        qp_to_rate_lambda={30: 0.05},
        accumulation_steps=1,
        clip_grad=1.0,
        kd_weight=0.5,
        kd_temperature=2.0,
        ce_weight=1.0,
        feature_weight=0.05,
        feature_layer="layer4",
        distortion_reconstruction_weight=0.25,
        normalize_rate_by_anchor=False,
    )
    metrics = run_epoch(
        loader,
        _RecordingPreprocessor(),
        _ValidationCodec(),
        _FeatureAnalyzer(),
        args,
        torch.device("cpu"),
    )
    assert metrics["clean_top1"] == pytest.approx(1.0)
    assert metrics["kd_loss"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["feature_loss"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["mask_rate"] == pytest.approx(0.0)


def test_analyzer_view_box_follows_the_torchvision_video_preset():
    transform = SimpleNamespace(resize_size=(128, 171), crop_size=(112, 112))
    # The preset stretches 128x128 to 128x171 and then center-crops 112x112, so the
    # analyzer only ever sees the middle 84 of 128 source columns.
    assert analyzer_view_box(transform, 128, 128) == (8, 22, 112, 84)


def test_analyzer_view_box_supports_shorter_side_resizing():
    transform = SimpleNamespace(resize_size=(128,), crop_size=(112,))
    assert analyzer_view_box(transform, 128, 256) == (8, 72, 112, 112)


def test_analyzer_view_box_is_none_without_preset_attributes():
    assert analyzer_view_box(object(), 128, 128) is None
    assert analyzer_view_box(None, 128, 128) is None


def test_analyzer_view_weight_is_none_when_every_pixel_counts():
    # outside_weight of one is plain full-frame MSE, so the caller skips weighting.
    assert analyzer_view_weight((8, 22, 112, 84), 128, 128, 1.0) is None
    assert analyzer_view_weight(None, 128, 128, 0.0) is None


def test_analyzer_view_weight_marks_the_border():
    weight = analyzer_view_weight((1, 1, 2, 2), 4, 4, 0.25)
    assert weight.shape == (1, 1, 1, 4, 4)
    assert float(weight[0, 0, 0, 1, 1]) == pytest.approx(1.0)
    assert float(weight[0, 0, 0, 2, 2]) == pytest.approx(1.0)
    for row, column in ((0, 0), (0, 3), (3, 0), (3, 3), (0, 2), (2, 0)):
        assert float(weight[0, 0, 0, row, column]) == pytest.approx(0.25)


def test_masked_mse_without_weight_matches_plain_mse():
    prediction = torch.zeros(1, 1, 3, 2, 2)
    target = torch.ones_like(prediction)
    assert masked_mse(prediction, target) == pytest.approx(1.0)


def test_masked_mse_with_a_zero_border_measures_only_the_crop():
    prediction = torch.zeros(1, 1, 1, 4, 4)
    target = torch.ones_like(prediction)
    # Errors inside the box are half as large as the border errors it excludes.
    prediction[..., 1:3, 1:3] = 0.5
    weight = analyzer_view_weight((1, 1, 2, 2), 4, 4, 0.0)
    assert masked_mse(prediction, target, weight) == pytest.approx(0.25)
    assert masked_mse(prediction, target) == pytest.approx(0.8125)


def test_compression_loss_can_ignore_pixels_outside_the_analyzer_view():
    source = torch.zeros(1, 1, 1, 4, 4)
    processed = source.clone()
    reconstruction = torch.ones_like(source)
    reconstruction[..., 1:3, 1:3] = 0.0
    bpp = torch.tensor([0.0])
    weight = analyzer_view_weight((1, 1, 2, 2), 4, 4, 0.0)
    _, _, full_frame, _, _ = compression_loss(source, processed, reconstruction, bpp)
    _, _, in_view, _, _ = compression_loss(
        source, processed, reconstruction, bpp, view_weight=weight
    )
    # The reconstruction is perfect where the network looks and wrong everywhere else.
    assert full_frame == pytest.approx(0.75)
    assert in_view == pytest.approx(0.0)


def test_rate_weight_protects_the_most_active_region():
    feature = torch.zeros(1, 1, 1, 2, 2)
    feature[0, 0, 0, 0, 0] = 1.0
    weight = build_rate_weight(feature, 1, 2, 2)
    assert weight.shape == (1, 1, 1, 2, 2)
    assert float(weight[0, 0, 0, 0, 0]) == pytest.approx(0.0)
    assert float(weight[0, 0, 0, 1, 1]) == pytest.approx(1.0)


def test_rate_weight_fills_the_border_outside_the_analyzer_box():
    feature = torch.zeros(1, 1, 1, 2, 2)
    feature[0, 0, 0, 0, 0] = 1.0
    weight = build_rate_weight(
        feature, 1, 4, 4, box=(1, 1, 2, 2), outside_weight=0.25
    )
    assert weight.shape == (1, 1, 1, 4, 4)
    # Min-max normalization can only produce 0 or 1 inside for a two-valued feature.
    assert float(weight[0, 0, 0, 1, 1]) == pytest.approx(0.0)
    assert float(weight[0, 0, 0, 2, 2]) == pytest.approx(1.0)
    for row, column in ((0, 0), (0, 3), (3, 0), (3, 3), (0, 2), (2, 0)):
        assert float(weight[0, 0, 0, row, column]) == pytest.approx(0.25)


def test_rate_weight_gamma_shrinks_the_protected_area():
    feature = torch.tensor([0.0, 0.5, 1.0]).reshape(1, 1, 1, 1, 3)
    plain = build_rate_weight(feature, 1, 1, 3, gamma=1.0)
    sharpened = build_rate_weight(feature, 1, 1, 3, gamma=2.0)
    assert float(plain[0, 0, 0, 0, 1]) == pytest.approx(0.5)
    assert float(sharpened[0, 0, 0, 0, 1]) == pytest.approx(0.75)


def test_masked_total_variation_averages_over_weighted_differences():
    target = torch.zeros(1, 1, 1, 2, 2)
    target[0, 0, 0, 0, 1] = 1.0
    ones = torch.ones(1, 1, 1, 2, 2)
    # One horizontal and one vertical step of size 1 over four counted pairs.
    assert masked_total_variation(target, ones) == pytest.approx(0.5)
    assert masked_total_variation(target, torch.zeros_like(ones)) == pytest.approx(0.0)


def test_masked_total_variation_skips_pairs_touching_a_protected_pixel():
    target = torch.zeros(1, 1, 1, 1, 3)
    target[0, 0, 0, 0, 1] = 1.0
    weight = torch.ones(1, 1, 1, 1, 3)
    weight[0, 0, 0, 0, 1] = 0.0
    # Both differences border the protected pixel, so nothing is charged.
    assert masked_total_variation(target, weight) == pytest.approx(0.0)


def test_masked_total_variation_penalizes_temporal_change():
    target = torch.zeros(1, 2, 1, 1, 1)
    target[0, 1] = 1.0
    assert masked_total_variation(target, torch.ones(1, 2, 1, 1, 1)) == pytest.approx(1.0)


def test_masked_total_variation_scales_with_a_uniformly_smaller_mask():
    target = torch.zeros(1, 1, 1, 2, 2)
    target[0, 0, 0, 0, 1] = 1.0
    ones = torch.ones(1, 1, 1, 2, 2)
    # Dividing by the pair count, not the weight mass, is what makes the mask a
    # lever at all: halving every weight has to halve the penalty.
    assert masked_total_variation(target, 0.5 * ones) == pytest.approx(
        0.5 * float(masked_total_variation(target, ones))
    )


def test_masked_total_variation_temporal_weight_targets_flicker():
    target = torch.zeros(1, 2, 1, 2, 2)
    target[0, 1] = 0.5
    ones = torch.ones(1, 2, 1, 2, 2)
    plain = masked_total_variation(target, ones)
    assert masked_total_variation(
        target, ones, temporal_weight=2.0
    ) == pytest.approx(2.0 * float(plain))


def test_weighted_yuv_leaves_luma_alone_and_scales_chroma():
    grey = torch.full((1, 1, 3, 1, 1), 0.5)
    converted = weighted_yuv(grey, 4.0)
    # A grey pixel has no chroma, so any chroma weight leaves it untouched.
    assert float(converted[0, 0, 0]) == pytest.approx(0.5)
    assert float(converted[0, 0, 1]) == pytest.approx(0.0, abs=1e-6)
    assert float(converted[0, 0, 2]) == pytest.approx(0.0, abs=1e-6)
    red = torch.zeros(1, 1, 3, 1, 1)
    red[0, 0, 0] = 1.0
    assert float(weighted_yuv(red, 2.0)[0, 0, 2]) == pytest.approx(1.0)


def test_masked_total_variation_chroma_weight_charges_colour_edges_more():
    ones = torch.ones(1, 1, 3, 1, 2)
    luma_edge = torch.zeros(1, 1, 3, 1, 2)
    luma_edge[0, 0, :, 0, 1] = 0.5
    colour_edge = torch.zeros(1, 1, 3, 1, 2)
    colour_edge[0, 0, 0, 0, 1] = 0.5
    colour_edge[0, 0, 2, 0, 1] = -0.5
    plain_ratio = float(masked_total_variation(colour_edge, ones)) / float(
        masked_total_variation(luma_edge, ones)
    )
    weighted_ratio = float(
        masked_total_variation(colour_edge, ones, chroma_weight=3.0)
    ) / float(masked_total_variation(luma_edge, ones, chroma_weight=3.0))
    assert weighted_ratio > plain_ratio


def test_rate_weight_keyframe_weight_only_touches_the_single_i_frame():
    feature = torch.zeros(1, 1, 3, 2, 2)
    weight = build_rate_weight(feature, 3, 2, 2, keyframe_weight=3.0)
    assert weight.shape == (1, 3, 1, 2, 2)
    assert float(weight[0, 0, 0, 0, 0]) == pytest.approx(3.0)
    assert float(weight[0, 1, 0, 0, 0]) == pytest.approx(1.0)
    assert float(weight[0, 2, 0, 0, 0]) == pytest.approx(1.0)


def test_clean_feature_layers_deduplicates_and_follows_weights():
    off = SimpleNamespace(feature_weight=0.0, mask_rate_weight=0.0)
    assert clean_feature_layers(off) == []
    both = SimpleNamespace(
        feature_weight=0.05,
        feature_layer="layer4",
        mask_rate_weight=1.0,
        mask_rate_layer="layer4",
    )
    assert clean_feature_layers(both) == ["layer4"]
    split = SimpleNamespace(
        feature_weight=0.05,
        feature_layer="layer4",
        mask_rate_weight=1.0,
        mask_rate_layer="layer3",
    )
    assert clean_feature_layers(split) == ["layer4", "layer3"]


def _mask_rate_args(target: str) -> SimpleNamespace:
    return SimpleNamespace(
        amp=False,
        codec_qps=[30],
        alpha=10.0,
        qp_to_rate_lambda={30: 0.05},
        accumulation_steps=1,
        clip_grad=1.0,
        kd_weight=0.0,
        ce_weight=1.0,
        feature_weight=0.0,
        feature_layer="layer4",
        distortion_reconstruction_weight=1.0,
        normalize_rate_by_anchor=False,
        mask_rate_weight=1.0,
        mask_rate_layer="layer4",
        mask_rate_target=target,
        mask_rate_gamma=1.0,
        mask_rate_outside_weight=1.0,
    )


def _run_mask_rate_epoch(target: str) -> dict[str, float]:
    torch.manual_seed(0)
    clips = torch.rand(2, 2, 3, 8, 8)
    labels = torch.zeros(2, dtype=torch.long)
    loader = DataLoader(TensorDataset(clips, labels), batch_size=2, shuffle=False)
    return run_epoch(
        loader,
        _RecordingPreprocessor(),
        _ValidationCodec(),
        _FeatureAnalyzer(),
        args=_mask_rate_args(target),
        device=torch.device("cpu"),
    )


def test_masked_rate_penalty_is_zero_for_an_identity_residual():
    assert _run_mask_rate_epoch("residual")["mask_rate"] == pytest.approx(0.0)


def test_masked_rate_penalty_charges_detail_in_the_output():
    assert _run_mask_rate_epoch("output")["mask_rate"] > 0.01


def test_preset_lines_drop_comments_and_split_inline_values():
    parser = PresetArgumentParser()
    assert parser.convert_arg_line_to_args("--rate-lambda 0.05  # tuned") == [
        "--rate-lambda",
        "0.05",
    ]
    assert parser.convert_arg_line_to_args("# only a comment") == []
    assert parser.convert_arg_line_to_args("   ") == []


@pytest.mark.parametrize(
    "preset", sorted(PRESET_DIR.glob("*.args")), ids=lambda path: path.name
)
def test_shipped_presets_parse(preset, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            f"@{preset}",
            "--data-root",
            "data",
            "--proxy-checkpoint",
            "proxy.pt",
        ],
    )
    args = parse_args()
    assert args.codec_qps == [30, 35, 40, 45]
    assert args.qp_sampling_weights is None
    assert args.checkpoint_metric == "task_bd_rate"


def test_validation_qp_grid_without_val_qps_keeps_the_anchor_cache_key():
    args = SimpleNamespace(codec_qps=[30, 35, 40, 45], val_qps=None)
    assert validation_qp_grid(args) == [30, 35, 40, 45]
    assert checkpoint_qp_grid(args) == [30, 35, 40, 45]


def test_validation_qp_grid_unions_the_reporting_grid():
    args = SimpleNamespace(codec_qps=[35, 45], val_qps=[25, 30, 35, 40, 45, 50])
    # Training QPs stay in the encode list because the dual controller steers on
    # their ratios; the reporting grid is what the checkpoint is chosen on.
    assert validation_qp_grid(args) == [25, 30, 35, 40, 45, 50]
    assert checkpoint_qp_grid(args) == [25, 30, 35, 40, 45, 50]


def test_validation_qp_grid_keeps_training_qps_outside_the_reporting_grid():
    args = SimpleNamespace(codec_qps=[30, 37], val_qps=[30, 40])
    assert validation_qp_grid(args) == [30, 37, 40]
    assert checkpoint_qp_grid(args) == [30, 40]


def test_qp_setting_borrows_the_nearest_trained_neighbour():
    lambdas = {30: 0.001, 35: 0.002, 40: 0.003, 45: 0.004}
    assert qp_setting(lambdas, 40) == pytest.approx(0.003)
    assert qp_setting(lambdas, 25) == pytest.approx(0.001)
    assert qp_setting(lambdas, 50) == pytest.approx(0.004)
    assert qp_setting(lambdas, 36) == pytest.approx(0.002)


def test_qp_setting_falls_back_to_the_default_for_an_empty_map():
    assert qp_setting({}, 30) == pytest.approx(0.0)
    assert qp_setting({}, 30, 0.5) == pytest.approx(0.5)


def test_smoothed_selection_metric_of_one_is_the_epoch_value():
    assert smoothed_selection_metric([-1.0, -5.0, -2.0], 1) == pytest.approx(-2.0)


def test_smoothed_selection_metric_averages_the_trailing_window():
    assert smoothed_selection_metric([-1.0, -5.0, -3.0], 3) == pytest.approx(-3.0)
    # A lucky single epoch no longer wins on its own: the window containing it is
    # what gets ranked, so its noise is averaged against its neighbours.
    assert smoothed_selection_metric([-1.0, -5.0, -3.0], 2) == pytest.approx(-4.0)


def test_smoothed_selection_metric_uses_a_short_history_as_is():
    assert smoothed_selection_metric([-4.0], 3) == pytest.approx(-4.0)


def test_smoothed_selection_metric_rejects_an_empty_history_or_window():
    with pytest.raises(ValueError):
        smoothed_selection_metric([-1.0], 0)
    with pytest.raises(ValueError):
        smoothed_selection_metric([], 3)


def test_parse_args_defaults_reproduce_the_previous_behaviour(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--data-root", "data", "--proxy-checkpoint", "proxy.pt"],
    )
    args = parse_args()
    # Every lever added for the masked rate-distortion work is inert by default,
    # so an existing command line still trains the run it used to train.
    assert args.distortion_outside_weight == pytest.approx(1.0)
    assert args.mask_rate_keyframe_weight == pytest.approx(1.0)
    assert args.mask_rate_chroma_weight == pytest.approx(1.0)
    assert args.mask_rate_temporal_weight == pytest.approx(1.0)
    assert args.val_qps is None
    assert args.checkpoint_smoothing == 1
    transform = SimpleNamespace(resize_size=(128, 171), crop_size=(112, 112))
    box = analyzer_view_box(transform, 128, 128)
    assert analyzer_view_weight(box, 128, 128, args.distortion_outside_weight) is None
