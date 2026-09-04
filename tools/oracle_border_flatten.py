"""Bound the reachable Task BD-rate of the analyzer-border mechanism, no training.

On 128x128 input the r3d_18 preset resizes to 128x171 and center-crops 112x112,
so 42.6% of every frame never reaches the task network. Every masked-rate preset
in this repo is a bet on that region: the preprocessor is supposed to flatten it,
the encoder is supposed to spend fewer bits there, and Top-1 is supposed to
survive because the analyzer's input is untouched.

This script measures the ceiling of that bet directly. Each variant rewrites the
border with a fixed analytic transform and leaves every pixel inside the crop
bit-identical to the source, then encodes with the real codec at the real QP
grid. Any Top-1 change is therefore not information loss -- it is the encoder
reallocating bits and the deblocking filter reaching across the crop boundary.

The headline numbers:

  anchor_bpp - variant_bpp   the border's marginal bitrate cost, an upper bound
                             on what any preprocessor restricted to the border
                             can save at this QP
  task BD-rate               how much of that saving survives as a rate-quality
                             gain once Top-1 is held fixed

If the best variant here does not reach roughly -10%, no amount of training on
--mask-rate-weight / --distortion-outside-weight will either, and the remaining
saving has to come from inside the crop. Run this before spending a GPU budget.

Needs ffmpeg, torch and torchvision. Run it where training runs, not locally.

  python tools/oracle_border_flatten.py --data-root /kaggle/input/... \
      --qps 30 35 40 45 --limit 100 --output-dir outputs/oracle_border

It lives inside the repository, unlike the verifiers in ../claudecode, because it
has to ship to whichever machine has ffmpeg and a GPU. ``--repo`` defaults to the
parent of this file's directory, so a plain clone needs no path flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parent.parent


def import_repo(repo: Path) -> dict[str, object]:
    """Put ``repo`` on ``sys.path`` and return the pieces this script reuses."""

    if not (repo / "train.py").is_file():
        raise SystemExit(f"--repo does not look like the project: {repo}")
    sys.path.insert(0, str(repo))
    import torch  # noqa: PLC0415
    from torch.nn import functional as F  # noqa: PLC0415

    from preprocessing import FrozenVideoAnalyzer, StandardVideoCodec  # noqa: PLC0415
    from preprocessing.evaluation import (  # noqa: PLC0415
        bootstrap_bd_rate,
        build_evaluation_dataset,
        calculate_bd_rate_details,
        dataset_sample_path,
    )
    from preprocessing.utils import topk_correct  # noqa: PLC0415
    from train import analyzer_view_box  # noqa: PLC0415

    return {
        "torch": torch,
        "F": F,
        "FrozenVideoAnalyzer": FrozenVideoAnalyzer,
        "StandardVideoCodec": StandardVideoCodec,
        "bootstrap_bd_rate": bootstrap_bd_rate,
        "build_evaluation_dataset": build_evaluation_dataset,
        "calculate_bd_rate_details": calculate_bd_rate_details,
        "dataset_sample_path": dataset_sample_path,
        "topk_correct": topk_correct,
        "analyzer_view_box": analyzer_view_box,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--data-root")
    parser.add_argument("--test-dir")
    parser.add_argument("--split", default="val")
    parser.add_argument("--analyzer", default="r3d_18")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--frame-size", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--val-ratio", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--qps", type=int, nargs="+", default=[30, 35, 40, 45])
    parser.add_argument("--codec", choices=("h264", "h265"), default="h264")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["dc_clip", "dc_frame", "blur", "freeze", "blur_freeze"],
        help="border transforms to measure; 'all' selects every registered one",
    )
    parser.add_argument(
        "--feather",
        type=int,
        default=4,
        help="pixels of linear blend just outside the crop, so the transform does "
        "not create an artificial step the encoder has to pay for",
    )
    parser.add_argument("--blur-radius", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="outputs/oracle_border")
    return parser.parse_args()


def border_alpha(torch, box, height, width, feather):
    """Return ``[1,1,H,W]`` blend weights: zero in the crop, one far outside it.

    Keeping alpha at exactly zero on the crop is what makes this an oracle. The
    analyzer's input pixels are the source pixels, so a Top-1 drop can only come
    from the codec, never from the transform.
    """

    top, left, view_h, view_w = box
    rows = torch.arange(height, dtype=torch.float32).view(height, 1)
    columns = torch.arange(width, dtype=torch.float32).view(1, width)
    distance = torch.maximum(
        torch.maximum(top - rows, rows - (top + view_h - 1)),
        torch.maximum(left - columns, columns - (left + view_w - 1)),
    ).clamp_min(0.0)
    if feather <= 0:
        alpha = (distance > 0).to(torch.float32)
    else:
        alpha = (distance / float(feather)).clamp(0.0, 1.0)
    return alpha.view(1, 1, height, width)


def box_blur(torch, F, clip, radius):
    """Replicate-padded box blur over ``[T,3,H,W]``; keeps the mean, no darkening."""

    if radius < 1:
        return clip
    padded = F.pad(clip, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=2 * radius + 1, stride=1)
def build_variants(torch, F, radius) -> dict[str, Callable]:
    """Border content generators, each returning a full ``[T,3,H,W]`` candidate."""

    def dc_clip(clip, mask):
        # One flat colour for the whole clip: the cheapest border a codec can
        # encode, spatially uniform and temporally static.
        weight = mask.expand_as(clip)
        total = (clip * weight).sum(dim=(0, 2, 3), keepdim=True)
        count = weight.sum(dim=(0, 2, 3), keepdim=True).clamp_min(1.0)
        return (total / count).expand_as(clip)

    def dc_frame(clip, mask):
        # Flat per frame, so the border still tracks global exposure changes.
        weight = mask.expand_as(clip)
        total = (clip * weight).sum(dim=(2, 3), keepdim=True)
        count = weight.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        return (total / count).expand_as(clip)

    def blur(clip, mask):
        return box_blur(torch, F, clip, radius)

    def freeze(clip, mask):
        # Removes the border's P-frame residual while keeping its I-frame texture,
        # which separates "detail is expensive" from "motion is expensive".
        return clip[:1].expand_as(clip)

    def blur_freeze(clip, mask):
        return box_blur(torch, F, clip[:1], radius).expand_as(clip)

    return {
        "dc_clip": dc_clip,
        "dc_frame": dc_frame,
        "blur": blur,
        "freeze": freeze,
        "blur_freeze": blur_freeze,
    }


def apply_variant(builder, clip, alpha, mask):
    """Blend a variant's border content over the source, leaving the crop untouched.

    ``alpha`` is exactly 0 inside the analyzer crop, so every pixel the network reads
    stays bit-identical. Note what the feather ring costs: where ``0 < alpha < 1`` the
    ``clip`` term survives, so a "freeze" border is only truly frozen in the fully
    weighted region. That is deliberate -- a hard temporal cut at the crop edge is the
    artifact the feather exists to avoid -- but it means the freeze variants bound the
    motion saving slightly loosely, not tightly.
    """

    content = builder(clip, mask)
    return (clip * (1.0 - alpha) + content * alpha).clamp(0.0, 1.0)


def encode(torch, StandardVideoCodec, clip, args, qp):
    module = StandardVideoCodec(
        args.codec, qp, fps=args.fps, preset=args.preset, ffmpeg=args.ffmpeg
    )
    reconstruction, bpp = module(clip.unsqueeze(0))
    return reconstruction[0], float(bpp[0])


def bd_rows(rows, variant):
    """Recast one variant's rows as an anchor/preprocessed pair for the BD helpers."""

    recast = []
    for row in rows:
        if row["variant"] == "anchor":
            method = "anchor"
        elif row["variant"] == variant:
            method = "preprocessed"
        else:
            continue
        recast.append({**row, "method": method})
    return recast


def main() -> None:
    args = parse_args()
    if not args.qps or len(set(args.qps)) != len(args.qps):
        raise SystemExit("--qps must contain at least one unique value")
    if any(qp < 0 or qp > 51 for qp in args.qps):
        raise SystemExit("--qps values must lie in [0, 51]")
    repo = import_repo(args.repo)
    torch = repo["torch"]
    F = repo["F"]
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)

    analyzer = repo["FrozenVideoAnalyzer"](args.analyzer).to(device).eval()
    box = repo["analyzer_view_box"](
        analyzer.transform, args.frame_size, args.frame_size
    )
    if box is None:
        raise SystemExit(
            f"{args.analyzer} exposes no resize/crop preset, so it has no border to "
            "flatten and this measurement is meaningless"
        )
    top, left, view_h, view_w = box
    share = (view_h * view_w) / float(args.frame_size**2)
    print(
        f"[oracle] analyzer view rows {top}:{top + view_h} cols {left}:{left + view_w} "
        f"of {args.frame_size}x{args.frame_size} -> {share:.1%} seen, "
        f"{1 - share:.1%} rewritable"
    )
    alpha = border_alpha(torch, box, args.frame_size, args.frame_size, args.feather)
    mask = (alpha > 0).to(torch.float32)
    print(
        f"[oracle] feather={args.feather}px: {float(mask.mean()):.1%} of pixels are "
        f"rewritten, mean blend weight {float(alpha.mean()):.3f}"
    )

    registry = build_variants(torch, F, args.blur_radius)
    names = sorted(registry) if args.variants == ["all"] else list(args.variants)
    unknown = [name for name in names if name not in registry]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; choose from {sorted(registry)}")

    dataset = repo["build_evaluation_dataset"](
        data_root=args.data_root,
        test_dir=args.test_dir,
        split=args.split,
        categories=analyzer.categories,
        frames=args.frames,
        stride=args.frame_stride,
        size=args.frame_size,
        limit=args.limit,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_video_path = output_dir / "per_video_metrics.csv"
    fields = [
        "sample_index",
        "source",
        "label",
        "variant",
        "qp",
        "bpp",
        "mse",
        "view_mse",
        "top1",
        "top5",
    ]
    per_video: list[dict] = []
    totals: dict[tuple[str, int], dict[str, float]] = defaultdict(
        lambda: dict.fromkeys(("videos", "bpp", "mse", "view_mse", "top1", "top5"), 0.0)
    )
    rows_slice = slice(top, top + view_h)
    columns_slice = slice(left, left + view_w)
    topk_correct = repo["topk_correct"]

    with per_video_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for sample_index in range(len(dataset)):
            clip, label = dataset[sample_index]
            source_path = str(repo["dataset_sample_path"](dataset, sample_index))
            source = clip.to(device).unsqueeze(0)
            label_tensor = torch.tensor([int(label)], device=device)
            candidates = {"anchor": clip}
            for name in names:
                candidates[name] = apply_variant(registry[name], clip, alpha, mask)
            for qp in args.qps:
                for variant, candidate in candidates.items():
                    decoded, bpp = encode(
                        torch, repo["StandardVideoCodec"], candidate, args, qp
                    )
                    decoded_device = decoded.to(device).unsqueeze(0)
                    with torch.no_grad():
                        logits = analyzer(decoded_device)
                    # Both fidelity numbers compare against the untouched source, so
                    # mse charges the rewritten border and view_mse does not.
                    row = {
                        "sample_index": sample_index,
                        "source": source_path,
                        "label": int(label),
                        "variant": variant,
                        "qp": int(qp),
                        "bpp": bpp,
                        "mse": float(F.mse_loss(decoded_device, source)),
                        "view_mse": float(
                            F.mse_loss(
                                decoded_device[..., rows_slice, columns_slice],
                                source[..., rows_slice, columns_slice],
                            )
                        ),
                        "top1": topk_correct(logits, label_tensor, 1),
                        "top5": topk_correct(logits, label_tensor, 5),
                    }
                    writer.writerow(row)
                    per_video.append(row)
                    bucket = totals[(variant, int(qp))]
                    bucket["videos"] += 1
                    for key in ("bpp", "mse", "view_mse", "top1", "top5"):
                        bucket[key] += float(row[key])
            if (sample_index + 1) % 10 == 0:
                print(f"[oracle] {sample_index + 1}/{len(dataset)} videos", flush=True)
    aggregate: list[dict] = []
    for (variant, qp), bucket in sorted(totals.items()):
        videos = max(bucket["videos"], 1.0)
        mse = bucket["mse"] / videos
        view_mse = bucket["view_mse"] / videos
        aggregate.append(
            {
                "variant": variant,
                "qp": qp,
                "videos": int(bucket["videos"]),
                "bpp": bucket["bpp"] / videos,
                "mse": mse,
                "psnr_db": -10.0 * math.log10(max(mse, 1e-12)),
                "view_mse": view_mse,
                "view_psnr_db": -10.0 * math.log10(max(view_mse, 1e-12)),
                "top1_percent": 100.0 * bucket["top1"] / videos,
                "top5_percent": 100.0 * bucket["top5"] / videos,
            }
        )
    by_variant: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in aggregate:
        by_variant[row["variant"]][row["qp"]] = row

    print("\nvariant       QP    bpp     d_bpp%   Top-1%   dTop-1   PSNR   viewPSNR")
    print("-" * 74)
    for variant in ("anchor", *names):
        for qp in args.qps:
            row = by_variant[variant][qp]
            anchor = by_variant["anchor"][qp]
            rate_delta = 100.0 * (row["bpp"] / anchor["bpp"] - 1.0)
            top1_delta = row["top1_percent"] - anchor["top1_percent"]
            print(
                f"{variant:<13} {qp:<5} {row['bpp']:.5f} {rate_delta:+7.2f}  "
                f"{row['top1_percent']:6.2f}  {top1_delta:+6.2f}  "
                f"{row['psnr_db']:5.2f}  {row['view_psnr_db']:6.2f}"
            )
        print("-" * 74)

    summary: dict[str, object] = {
        "codec": args.codec,
        "qps": list(args.qps),
        "videos": len(dataset),
        "analyzer": args.analyzer,
        "analyzer_view_box": list(box),
        "view_share": share,
        "feather": args.feather,
        "blur_radius": args.blur_radius,
        "rewritten_pixel_share": float(mask.mean()),
        "aggregate": aggregate,
        "variants": {},
    }
    print("\nvariant        task BD-rate    95% CI            viewPSNR BD-rate   "
          "exchange-rate check")
    print("-" * 92)
    calculate = repo["calculate_bd_rate_details"]
    bootstrap = repo["bootstrap_bd_rate"]
    for variant in names:
        aggregate_pair = bd_rows(aggregate, variant)
        video_pair = bd_rows(per_video, variant)
        task = calculate(aggregate_pair, "top1_percent")
        view = calculate(aggregate_pair, "view_psnr_db")
        uncertainty = bootstrap(
            video_pair,
            "top1_percent",
            samples=args.bootstrap_samples,
            confidence_level=args.confidence_level,
            seed=args.bootstrap_seed,
        )
        # Cross-check: the measured exchange rate on this task is 1 Top-1 point =
        # 3.3 BD points and 1 bpp point = 0.95 BD points. A PCHIP BD-rate far from
        # this estimate usually means the curves barely overlap, not a real win.
        anchor_bpp = sum(by_variant["anchor"][qp]["bpp"] for qp in args.qps)
        variant_bpp = sum(by_variant[variant][qp]["bpp"] for qp in args.qps)
        rate_delta = 100.0 * (variant_bpp / anchor_bpp - 1.0)
        top1_delta = sum(
            by_variant[variant][qp]["top1_percent"]
            - by_variant["anchor"][qp]["top1_percent"]
            for qp in args.qps
        ) / len(args.qps)
        predicted = 0.95 * rate_delta - 3.3 * top1_delta
        task_value = task["bd_rate_percent"]
        view_value = view["bd_rate_percent"]
        interval = (
            f"[{uncertainty['lower_percent']:+.2f}, {uncertainty['upper_percent']:+.2f}]"
            if uncertainty.get("lower_percent") is not None
            else "n/a"
        )
        print(
            f"{variant:<14} "
            f"{'n/a' if task_value is None else f'{task_value:+8.2f}%':>12}   "
            f"{interval:<18}"
            f"{'n/a' if view_value is None else f'{view_value:+8.2f}%':>12}       "
            f"{predicted:+8.2f}%"
        )
        summary["variants"][variant] = {
            "task_bd_rate_percent": task_value,
            "task_bd_rate_details": task,
            "task_bd_rate_bootstrap": uncertainty,
            "view_psnr_bd_rate_percent": view_value,
            "view_psnr_bd_rate_details": view,
            "mean_rate_delta_percent": rate_delta,
            "mean_top1_delta_points": top1_delta,
            "exchange_rate_estimate_percent": predicted,
        }
    best = min(
        (
            (name, detail["task_bd_rate_percent"])
            for name, detail in summary["variants"].items()
            if detail["task_bd_rate_percent"] is not None
        ),
        key=lambda pair: pair[1],
        default=(None, None),
    )
    summary["best_variant"] = best[0]
    summary["best_task_bd_rate_percent"] = best[1]
    summary_path = output_dir / "oracle_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    if best[0] is None:
        print("[oracle] no variant produced a usable curve; widen --qps or --limit")
    else:
        print(
            f"[oracle] ceiling of the border mechanism on this data: "
            f"{best[1]:+.2f}% task BD-rate via '{best[0]}'"
        )
        if best[1] > -10.0:
            print(
                "[oracle] that is short of the -10% goal, and no preprocessor "
                "confined to the border can beat a transform that deletes it "
                "outright. The remaining saving has to come from inside the crop "
                "(--mask-rate-chroma-weight, --mask-rate-temporal-weight, "
                "--mask-rate-keyframe-weight, --max-residual, or a lower "
                "--rate-lambda with QP conditioning)."
            )
        else:
            print(
                "[oracle] the mechanism alone clears the goal, so training it is "
                "worth a GPU budget: run presets/v3_masked_rate_only.args and "
                "sweep --mask-rate-weight 0.25/1/4."
            )
    print(f"[oracle] wrote {per_video_path} and {summary_path}")


if __name__ == "__main__":
    main()
