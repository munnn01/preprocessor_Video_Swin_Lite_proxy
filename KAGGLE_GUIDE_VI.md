# Các cell Kaggle cho task-masked RD

Bật GPU và Internet cho Kaggle Notebook, sửa `DATA` nếu dataset gắn ở đường dẫn
khác. **Không Run All.** Cell 4 là cell quyết định: nó đo trần của cơ chế border
mà không cần train, và kết quả của nó nói cho bạn biết có nên tiêu GPU budget cho
Cell 7-9 hay không.

Bản này thêm các tùy chọn cho task-masked RD, tất cả đều trơ ở giá trị mặc định:
`--distortion-outside-weight`, ba lever phụ `--mask-rate-{keyframe,chroma,temporal}-weight`,
`--val-qps`, `--checkpoint-smoothing`, cộng preset `v3_masked_rate_only.args` và
PSNR đo riêng trong vùng analyzer nhìn thấy.

## Cell 1 — Clone repository và cài đặt

```python
%cd /kaggle/working
!git clone -q -b main https://github.com/munnn01/preprocessor_Video_Swin_Lite_proxy.git codingggbyclaude
%cd /kaggle/working/codingggbyclaude
%pip install -q --no-cache-dir -r requirements.txt
!git log --oneline -1
!ffmpeg -version | head -1
```

## Cell 2 — Đường dẫn

```python
DATA = "/kaggle/input/datasets/rohanmallick/kinetics-train-5per/kinetics400_5per/kinetics400_5per/train"
PROJECT = "/kaggle/working/codingggbyclaude"
PROXY_DIR = "/kaggle/working/checkpoints/h264_film_deeper3d"
CACHE_DIR = "/kaggle/working/precomputed_codec/h264"
ORACLE_DIR = "/kaggle/working/oracle_border"
CONTROL_DIR = "/kaggle/working/checkpoints/v1_parity"
MODEL_DIR = "/kaggle/working/checkpoints/v3_masked_rate_only"
SWEEP_DIR = "/kaggle/working/checkpoints/sweep"
EVAL_DIR = "/kaggle/working/real_codec_eval"
VIS_DIR = "/kaggle/working/visualization"
```

`DATA` trỏ trực tiếp tới thư mục chứa các thư mục lớp. Không cần có `val/`; các
script tự tạo validation split phân tầng trong bộ nhớ.

## Cell 3 — Kiểm tra nhánh tới nguyên vẹn (khoảng 5 giây)

```python
!python -m pytest "$PROJECT/tests" -q

import sys
from types import SimpleNamespace

sys.path.insert(0, PROJECT)
from train import analyzer_view_box, analyzer_view_weight

box = analyzer_view_box(
    SimpleNamespace(resize_size=(128, 171), crop_size=(112, 112)), 128, 128
)
top, left, view_h, view_w = box
print("analyzer view:", box, f"= {view_h * view_w / (128 * 128):.1%} mỗi frame")
print("mặc định vẫn trơ:", analyzer_view_weight(box, 128, 128, 1.0) is None)
```

82 test phải pass. Dòng cuối in `True` nghĩa là ở mặc định đường distortion vẫn
đúng `F.mse_loss` cũ, nên các run cũ tái tạo được nguyên vẹn trên nhánh này.

## Cell 4 — Trần của cơ chế border, không cần train (cell quyết định)

Mỗi variant ghi lại vùng border bằng một phép biến đổi cố định, giữ **từng pixel
trong vùng crop giống bit-by-bit với ảnh gốc**, rồi encode bằng codec thật. Vì
analyzer đọc đúng pixel gốc, mọi thay đổi Top-1 đều không phải mất thông tin — nó
là encoder phân bổ lại bit và deblocking filter với qua biên crop.

```python
!python -u "$PROJECT/tools/oracle_border_flatten.py" \
  --data-root "$DATA" \
  --val-ratio 0.2 --seed 42 \
  --frames 16 --frame-stride 2 --frame-size 128 \
  --limit 100 \
  --qps 30 35 40 45 \
  --codec h264 --fps 30 --preset medium \
  --variants dc_clip blur freeze \
  --feather 4 \
  --device cuda \
  --output-dir "$ORACLE_DIR"
```

`--val-ratio 0.2 --seed 42` phải trùng với `train.py` (đó là mặc định của nó).
Lệch một trong hai thì trần được đo trên tập clip khác với tập mà các run sẽ báo
cáo, và con số không còn chặn được gì.

Chi phí: `(số variant + 1) × số QP × số clip` lần gọi FFmpeg — với 3 variant, 4 QP,
100 clip là 1600 lần. Cần nhanh hơn thì `--limit 50` hoặc `--variants dc_clip`.

Đọc hai số: `anchor_bpp - variant_bpp` là chi phí bit thật của vùng border, tức
chặn trên của mọi thứ một preprocessor chỉ sửa border có thể tiết kiệm; Task
BD-rate là phần còn sống sót sau khi giữ Top-1 cố định. Nếu variant tốt nhất không
tiến gần −10%, không `--mask-rate-weight` nào làm được, phần còn lại phải lấy từ
trong vùng crop — bỏ Cell 9 và đổi hướng thay vì quét tham số.

Ba variant có ý nghĩa khác nhau: `dc_clip` là một màu cho cả clip (trần lỏng nhất),
`blur` giữ cấu trúc thô, `freeze` tách chi phí chuyển động khỏi chi phí chi tiết
không gian. Trong vành feather `alpha < 1` nên border của `freeze` chỉ đứng yên
tuyệt đối ở phần trọng số đầy đủ (35.2% frame ở `--feather 4`, so với 42.6% được
phép sửa) — trần của các variant freeze vì thế lỏng về phía an toàn.

## Cell 5 — Pre-compute codec xác định, tách train/val

Chỉ chạy FFmpeg một lần cho mỗi clip/QP. Raw pipe được so pixel/BPP với đường PNG
cũ trước khi cache và dùng đúng 2 FFmpeg workers.

```python
!python -u "$PROJECT/precompute_codec.py" \
  --data-root "$DATA" \
  --codec h264 \
  --qps 30 35 40 45 \
  --fps 30 \
  --preset medium \
  --codec-io pipe \
  --codec-workers 2 \
  --ffmpeg-threads 1 \
  --verify-pipe \
  --frames 16 \
  --frame-stride 2 \
  --frame-size 128 \
  --val-ratio 0.1 \
  --seed 42 \
  --output-dir "$CACHE_DIR"
```

Cache `uint8` gồm một clip gốc và bốn reconstruction nên có thể lớn hơn dữ liệu
video nén. Khi quota `/kaggle/working` không đủ, thêm `--limit-train N` và
`--limit-val M`, hoặc dùng Kinetics subset nhỏ hơn.

## Cell 6 — Distill H.264 proxy từ cache

```python
!python -u "$PROJECT/train_proxy.py" \
  --precomputed-root "$CACHE_DIR" \
  --codec h264 \
  --qps 30 35 40 45 \
  --fps 30 \
  --preset medium \
  --frames 16 \
  --frame-stride 2 \
  --frame-size 128 \
  --epochs 20 \
  --batch-size 8 \
  --workers 4 \
  --hidden-channels 48 \
  --latent-channels 64 \
  --bottleneck-channels 96 \
  --blocks-per-stage 2 \
  --film-channels 64 \
  --qp-step-divisor 12 \
  --clip-grad 1.0 \
  --scheduler-factor 0.5 \
  --scheduler-patience 3 \
  --amp \
  --output-dir "$PROXY_DIR"
```

Checkpoint lưu cả optimizer, AMP scaler và scheduler để resume đúng. Proxy shallow
cũ không tương thích kiến trúc này nên phải train từ epoch 1 với `PROXY_DIR` mới;
cache codec đã tạo trước đây vẫn dùng lại được.

## Cell 7 — Run đối chứng (bắt buộc chạy trước)

```python
!python -u "$PROJECT/train.py" @"$PROJECT/presets/v1_parity.args" \
  --data-root "$DATA" \
  --proxy-checkpoint "$PROXY_DIR/best.pt" \
  --codec-fps 30 \
  --codec-preset medium \
  --frames 16 \
  --frame-stride 2 \
  --frame-size 128 \
  --limit-train 2000 \
  --limit-val 400 \
  --epochs 10 \
  --batch-size 2 \
  --accumulation-steps 4 \
  --workers 4 \
  --amp \
  --checkpoint-smoothing 3 \
  --output-dir "$CONTROL_DIR"
```

`--checkpoint-smoothing 3` ở đây **không phải** tùy chọn. `v1_parity.args` không
đặt cờ này nên mặc định là 1, tức chọn `best.pt` bằng argmin một epoch trên một
BD-rate nhiễu. Ở mức nhiễu của pipeline này, luật chọn đó tự tặng khoảng −1.6 điểm
BD-rate lạc quan, cửa sổ 3 còn −0.6. Nếu nhánh mới dùng cửa sổ 3 mà đối chứng dùng
1, phần thắng có thể chỉ là chênh lệch của luật chọn. Hai nhánh phải giống nhau.

## Cell 8 — v3_masked_rate_only: đúng một cơ chế

```python
!python -u "$PROJECT/train.py" @"$PROJECT/presets/v3_masked_rate_only.args" \
  --data-root "$DATA" \
  --proxy-checkpoint "$PROXY_DIR/best.pt" \
  --codec-fps 30 \
  --codec-preset medium \
  --frames 16 \
  --frame-stride 2 \
  --frame-size 128 \
  --limit-train 2000 \
  --limit-val 400 \
  --epochs 10 \
  --batch-size 2 \
  --accumulation-steps 4 \
  --workers 4 \
  --amp \
  --output-dir "$MODEL_DIR"
```

Preset này là `v1_parity` cộng đúng hai thay đổi, nên kết quả đọc được:
`--mask-rate-weight 1.0` (phạt bitrate có mask) và `--distortion-outside-weight 0.0`
(cho phép tiêu vùng border mà phạt kia giải phóng). Thiếu cờ thứ hai thì `alpha=10`
trên MSE toàn khung tính tiền vùng border gấp khoảng 14.8 lần trong khi MSE trong
crop không đổi, và hai số hạng triệt tiêu nhau.

Dùng `v3_masked_rate.args` thay preset này cũng chạy, nhưng nó đồng thời bật KD 0.5,
feature 0.05 và đổi Adam sang AdamW weight decay 0.01 — thắng hay thua đều không
quy được cho cơ chế nào.

Bảy preset có sẵn:

| Preset | Objective |
| --- | --- |
| `v1_parity.args` | đối chứng: `eta=1`, không KD, không feature, không masked |
| `v2_distill.args` | mặc định v2: `eta=0.25`, KD 0.5, feature 0.05 |
| `v3_masked_rate.args` | `eta=1`, KD 0.5, feature 0.05, masked TV trên output |
| `v3_masked_rate_conservative.args` | masked TV chỉ trên residual, chỉ trong crop |
| `v3_masked_rate_only.args` | v1_parity + masked TV + distortion bỏ border |
| `v4_qp_dual_rate.args` | dual control riêng cho từng QP, mục tiêu tiết kiệm 2% bpp |
| `v5_direct_rate.args` | primal chỉ trên proxy, hiệu chỉnh bằng BPP thật |

## Cell 9 — Quét `--mask-rate-weight`

Chỉ chạy sau khi Cell 4 cho thấy cơ chế có chỗ để thắng. Divisor của masked TV đã
đổi sang pair count trên nhánh này nên **giá trị `mask_rate` trong log không so được
với các run cũ**, và hướng dẫn sweep cũ cũng không chuyển sang được — phải quét lại.

```python
import subprocess

for weight in ("0.25", "1.0", "4.0"):
    out = f"{SWEEP_DIR}/w{weight}"
    print("=" * 72, f"\nmask-rate-weight {weight} -> {out}", flush=True)
    subprocess.run([
        "python", "-u", f"{PROJECT}/train.py",
        f"@{PROJECT}/presets/v3_masked_rate_only.args",
        "--data-root", DATA,
        "--proxy-checkpoint", f"{PROXY_DIR}/best.pt",
        "--codec-fps", "30", "--codec-preset", "medium",
        "--frames", "16", "--frame-stride", "2", "--frame-size", "128",
        "--limit-train", "2000", "--limit-val", "400",
        "--epochs", "5", "--batch-size", "2", "--accumulation-steps", "4",
        "--workers", "4", "--amp",
        "--mask-rate-weight", weight,
        "--output-dir", out,
    ], check=True)
```

Ba run 10 epoch không vừa một session Kaggle, nên sweep dùng 5 epoch để xếp hạng,
rồi chạy lại cấu hình thắng ở 10 epoch bằng Cell 8. Nếu vẫn quá dài, tách mỗi
`weight` thành một version notebook riêng.

Với ứng viên cuối cùng, thêm `--val-qps 30 32 35 37 40 42 45` để lưới chọn
`best.pt` trùng lưới báo cáo của Cell 10. Nó encode 7 QP mỗi epoch thay vì 4 nên
validation chậm hơn khoảng 75%; chỉ đáng cho run cuối.

## Cell 10 — Đánh giá codec thật, cả hai nhánh

```python
!python -u "$PROJECT/evaluate_real_codec.py" \
  --checkpoint "$CONTROL_DIR/best.pt" \
  --data-root "$DATA" \
  --codecs h264 \
  --qps 30 32 35 37 40 42 45 \
  --bootstrap-samples 2000 \
  --device cuda \
  --output-dir "$EVAL_DIR/v1_parity"

!python -u "$PROJECT/evaluate_real_codec.py" \
  --checkpoint "$MODEL_DIR/best.pt" \
  --data-root "$DATA" \
  --codecs h264 \
  --qps 30 32 35 37 40 42 45 \
  --bootstrap-samples 2000 \
  --device cuda \
  --output-dir "$EVAL_DIR/v3_masked_rate_only"
```

Bỏ `--limit` cho số báo cáo chính thức; chỉ thêm `--limit 200` khi chạy thử nhanh.
Script tự đọc `val_ratio` và `seed` trong checkpoint để tái tạo đúng validation
phân tầng, không cần tạo `val/`, symlink hay cache precompute.

Ngoài các file cũ (`metrics.csv`, `per_video_metrics.csv`, `clean_metrics.json`,
`evaluation_config.json`, `bd_rate.json`, hai file PNG), nhánh này ghi thêm
`view_mse` / `view_psnr_db` cho từng QP và `view_psnr_bd_rate_percent` trong
`bd_rate.json`: PSNR chỉ tính trên vùng analyzer nhìn thấy. Với preset này
`psnr_db` toàn khung **phải** xấu đi — đó chính là món đang mua — nên con số cần
đọc là `view_psnr_db`.

## Cell 11 — Bảng so sánh

```python
import json
from pathlib import Path


def fmt(value, width=12):
    return f"{value:>+{width}.2f}" if value is not None else f"{'n/a':>{width}}"


def read(directory, codec="h264"):
    data = json.loads(Path(directory, "bd_rate.json").read_text())[codec]
    boot = data["task_bootstrap"]
    return data, boot


runs = {
    "v1_parity": f"{EVAL_DIR}/v1_parity",
    "v3_masked_rate_only": f"{EVAL_DIR}/v3_masked_rate_only",
}
print(f"{'run':<22}{'task BD':>12}{'CI 95%':>22}{'PSNR BD':>12}{'view PSNR BD':>14}")
for name, directory in runs.items():
    data, boot = read(directory)
    low, high = boot.get("lower_percent"), boot.get("upper_percent")
    ci = "n/a" if low is None else f"[{low:+.2f}, {high:+.2f}]"
    print(
        f"{name:<22}{fmt(data['task_bd_rate_percent'])}{ci:>22}"
        f"{fmt(data['psnr_bd_rate_percent'])}"
        f"{fmt(data['view_psnr_bd_rate_percent'], 14)}"
    )
```

Chỉ so hai run đo trên cùng toàn bộ validation. Khoảng tin cậy là paired bootstrap
theo video, nên nó trả lời đúng câu hỏi cần trả lời: chênh lệch này có sống sót khi
đổi tập clip hay không.

## Cell 12 — Trực quan hóa Top-1

```python
!python -u "$PROJECT/visualize_pipeline.py" \
  --checkpoint "$MODEL_DIR/best.pt" \
  --data-root "$DATA" \
  --sample-index 0 \
  --codec h264 \
  --codec-qp 35 \
  --device cuda \
  --output-dir "$VIS_DIR"
```

## Cell 13 — Nén kết quả và link tải

```python
%cd /kaggle/working
!zip -qr task_masked_rd_results.zip checkpoints real_codec_eval visualization oracle_border

from IPython.display import FileLink

FileLink("/kaggle/working/task_masked_rd_results.zip")
```

## Đọc gì trong log

- `[setup] analyzer view: rows 8:120 cols 22:106 of 128x128 (57.4% of every frame)`.
  Analyzer chỉ nhìn 57.4% mỗi frame; 42.6% còn lại vẫn tốn bit nhưng không ảnh
  hưởng được dự đoán. Đây là đòn bpp mạnh nhất hiện có và cũng là chỗ người đọc dễ
  phản biện nhất, nên phải nói rõ trong luận văn hoặc đặt các cờ về mặc định.
- `[warn]` về distortion toàn khung: xuất hiện khi `--mask-rate-outside-weight` khác 0
  mà `--distortion-outside-weight` vẫn là 1.0, tức đang phạt bitrate ở vùng border
  rồi lại trả tiền MSE cho đúng vùng đó. Đó là cấu hình tự triệt tiêu.
- `[setup] QP sampling: uniform over [30, 35, 40, 45]`. Đừng đặt
  `--qp-sampling-weights`: bốn QP khớp đa thức bậc 3 là nội suy chính xác với 0 bậc
  tự do, và cửa sổ tích phân BD-rate nằm chủ yếu trong dải QP 30-40.
- `mask_rate` trong dòng `train=` / `valid=`. Chọn `--mask-rate-weight` theo gradient
  chứ không theo giá trị loss: ở MSE 0.002 sai số tuyệt đối trung bình khoảng 0.045
  nên `alpha * d(MSE)/dz` xấp xỉ 0.9 mỗi pixel, tức weight 1.0 tạo áp lực tương
  đương. Giá trị này không so được với run trước nhánh này.
- Dòng chọn checkpoint. Mỗi run lưu `best_loss.pt`, `best_ce.pt`, `best_top1.pt`,
  `best_task_bd_rate.pt`; `best.pt` theo `--checkpoint-metric` (mặc định Task BD-rate)
  và theo trung bình cửa sổ `--checkpoint-smoothing`.

`--limit-val 400` chỉ để xếp hạng epoch. Trên 400 clip, `bpp` sai khoảng 0.06 điểm
nhưng Top-1 lạc quan khoảng 0.69 điểm, tương đương 2.3 điểm BD-rate. Sau khi chốt
cấu hình, đo lại trên toàn bộ validation trước khi báo cáo. Tỉ giá đã đo trên
pipeline này: 1 điểm Top-1 bằng 3.3 điểm BD-rate, 1 điểm bpp bằng 0.95 điểm BD-rate.
