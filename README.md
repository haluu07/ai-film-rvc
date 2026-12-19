# AI Film RVC Voice Pipeline (`ai_film_rvc`)

Pipeline Python chạy **local trên GPU (PyTorch/CUDA)** với một lệnh duy nhất `run_all.py` để sản xuất track thoại lồng tiếng cho phim AI:

```
search_and_fetch  ──►  clean_and_split  ──►  ensure_model  ──►  convert_lines  ──►  export_final
(YouTube + yt-dlp      (UVR5 / Demucs        (Dùng model có     (Chuyển đổi giọng   (Ghép đúng
 + ffmpeg cắt đoạn)     htdemucs + Silero     sẵn hoặc tự train  theo diễn xuất      start_sec, xử lý
                        VAD + lọc dataset)    khi đủ audio sạch) gốc từng shot)      overlap, -16 LUFS)
```

Khai báo sẵn 6 nhân vật trong `config.yaml` (tự sinh nếu chưa tồn tại):
- `domixi` — Độ Mixi (`min_clean_minutes: 5`, `pitch: 0`)
- `nhism` — Nhism Refund Gaming (`min_clean_minutes: 5`, `pitch: 0`)
- `rambo` — Rambo Refund Gaming (`min_clean_minutes: 5`, `pitch: 0`)
- `qnt` — QNT Refund Gaming (`min_clean_minutes: 5`, `pitch: 0`)
- `thayonip` — Thầy Onip Refund Gaming (`min_clean_minutes: 5`, `pitch: 0`)
- `snake` — Snake Refund Gaming (`min_clean_minutes: 5`, `pitch: 0`)

---

## 1. Cấu trúc thư mục

```text
ai_film_rvc/
├── run_all.py                  # Entrypoint CLI duy nhất
├── config.yaml                 # Cấu hình 6 nhân vật, queries, ngưỡng lọc, RVC, export
├── requirements.txt            # Danh sách thư viện Python
├── state.json                  # Trạng thái từng stage/shot để hỗ trợ --resume
├── raw_downloads/{character}/  # Audio tải về từ YouTube & cắt đoạn bằng ffmpeg
├── separated/{character}/      # Vocal đã tách nhạc nền/SFX (UVR5 hoặc Demucs htdemucs)
├── dataset/{character}/        # Clip sạch mono 40kHz/48kHz (3-10s) + metadata.csv
├── dataset_review/{character}/ # Clip nghi ngờ (clipping, SNR thấp, quá nhỏ...) + review_metadata.csv
├── models/{character}/         # Model RVC (.pth và .index)
├── scenes_vo/                  # File thu âm diễn xuất gốc (vd: s01_d01_domixi.wav)
├── timeline/shots.csv          # Kịch bản mốc thời gian & tham số RVC theo từng shot
└── outputs/
    ├── lines/                  # Audio từng câu sau khi chuyển đổi giọng
    └── mix/film_dialogue.wav   # Master dialogue track (-16 LUFS, không nhạc nền)
```

---

## 2. Kiểm tra `nvidia-smi` trước khi cài PyTorch / CUDA

> **Quan trọng:** Không cài `torch` mặc định từ PyPI trước khi đối chiếu driver GPU, vì dễ bị cài nhầm bản CPU-only.

### Bước 2.1: Khởi tạo môi trường ảo (khuyến nghị Python 3.10 hoặc 3.11 nếu dùng RVC/Applio/rvc-python)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
```

### Bước 2.2: Đối chiếu phiên bản CUDA từ `nvidia-smi`

```bash
nvidia-smi
```

Xem dòng `CUDA Version: XX.Y` ở góc phải trên bảng `nvidia-smi`, sau đó chọn đúng wheel PyTorch:

| `CUDA Version` trên `nvidia-smi` | Lệnh cài PyTorch/torchaudio phù hợp |
| --- | --- |
| `>= 12.4` | `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124` |
| `12.1 – 12.3` | `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121` |
| `11.8 – 12.0` | `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118` |
| Không có GPU NVIDIA | `pip install torch torchaudio` (chạy CPU, rất chậm khi tách nhạc/train) |

### Bước 2.3: Kiểm tra PyTorch đã nhận CUDA và `ffmpeg`

```bash
python -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
ffmpeg -version
```

### Bước 2.4: Cài các thư viện còn lại

```bash
pip install -r requirements.txt
```

Nếu `onnxruntime-gpu` xung đột với phiên bản CUDA hiện tại, kiểm tra bảng tương thích ONNX Runtime hoặc tạm dùng `pip install onnxruntime` (Demucs vẫn chạy GPU bình thường qua PyTorch).

### Bước 2.5: Cấu hình backend RVC (Train & Infer)

Pipeline hỗ trợ các backend trong `config.yaml`:
- `rvc.trainer_backend`: `applio` | `rvc_webui` | `custom_cmd`
- `rvc.infer_backend`: `rvc_python` | `applio` | `rvc_webui` | `custom_cmd`

Nếu dùng **Applio** hoặc **RVC-WebUI** đã cài sẵn trên máy, chỉ cần điền đường dẫn thư mục vào `rvc.repo_dir` trong `config.yaml`. Nếu đã có sẵn file `.pth` và `.index`, đặt trực tiếp vào `models/{character}/` (stage `ensure_model` sẽ tự nhận và bỏ qua bước train).

---

## 3. Cách chạy `run_all.py`

### Lệnh đầy đủ (khuyến nghị)

```bash
python run_all.py \
  --config config.yaml \
  --script timeline/shots.csv \
  --output outputs/mix/film_dialogue.wav \
  --resume
```

### Windows PowerShell (một dòng)

```powershell
python run_all.py --config config.yaml --script timeline/shots.csv --output outputs/mix/film_dialogue.wav --resume
```

### Các tuỳ chọn hữu ích

| Cờ CLI | Ý nghĩa |
| --- | --- |
| `--resume` | Đọc `state.json`, bỏ qua nhân vật/shot đã hoàn tất và không đổi input/params. |
| `--character domixi nhism` | Chỉ chạy một hoặc vài nhân vật (hỗ trợ cả dấu phẩy: `--character domixi,nhism`). |
| `--dry-run` | Kiểm tra kế hoạch chạy toàn pipeline mà không tải mạng, không train, không ghi audio. |
| `--mode strict-auto` | Chế độ mặc định nghiêm ngặt: thiếu model `.pth` sẽ báo lỗi riêng cho shot đó (không làm sập cả batch). |
| `--mode bootstrap` | Chế độ dựng thử: tự tạo checklist `TRAINING_STATUS.txt` nếu thiếu dữ liệu và cho phép passthrough VO gốc để test ghép timeline & chuẩn hoá `-16 LUFS`. |
| `--stages clean_and_split,ensure_model` | Chạy lại một tập stage cụ thể theo đúng thứ tự. |

Ví dụ kiểm tra thử (dry-run):

```powershell
python run_all.py --config config.yaml --script timeline/shots.csv --output outputs/mix/film_dialogue.wav --dry-run
```

---

## 4. Quy trình rà soát `dataset_review/{character}/`

Trong stage `clean_and_split`, mỗi đoạn vocal sau khi tách bằng UVR5 (hoặc Demucs `htdemucs`) và cắt bằng Silero VAD (3–10 giây, mono 40kHz/48kHz) sẽ được đo các chỉ số chất lượng.

- Clip **đạt chuẩn** -> lưu tại `dataset/{character}/` kèm `metadata.csv`.
- Clip **nghi ngờ/lỗi** -> đẩy sang `dataset_review/{character}/` kèm `review_metadata.csv`.

Các nhãn lý do phổ biến trong cột `reason` của `review_metadata.csv`:

| Nhãn `reason` | Ý nghĩa | Cách xử lý |
| --- | --- | --- |
| `clipping_detected` / `clipping_burst` | Vỡ tiếng / chạm ngưỡng 0 dBFS quá nhiều mẫu liên tiếp | Nên bỏ qua hoặc chỉ giữ nếu nghe vẫn không rè. |
| `peak_too_hot` | Đỉnh sóng sát 0 dBFS (`> -0.1 dB`) | Nghe thử; nếu không méo có thể hạ nhẹ gain rồi chuyển vào `dataset/`. |
| `too_quiet` | Âm lượng trung bình quá nhỏ (`< -38 dBFS`) | Thường là tiếng thì thầm hoặc đoạn nhiễu nhỏ; nên loại bỏ. |
| `low_snr` | Tỉ lệ tín hiệu/nhiễu thấp (`< 12 dB`), có thể dính nhạc nền/quạt gió/tiếng game | Nghe kỹ; nếu giọng sạch vẫn có thể cứu sang `dataset/`. |
| `low_speech_ratio` | Tỉ lệ lời nói thấp (`< 55%`), nhiều khoảng lặng/SFX | Có thể cắt gọn lại hoặc bỏ. |
| `dc_offset` | Lệch tâm DC (`> 0.05`) | Nên lọc high-pass hoặc loại bỏ. |

Sau khi nghe kiểm tra và **chuyển các clip đạt yêu cầu** từ `dataset_review/{character}/` sang `dataset/{character}/`, chạy lại từ stage kiểm tra/train model:

```powershell
python run_all.py --config config.yaml --script timeline/shots.csv --output outputs/mix/film_dialogue.wav --stages ensure_model,convert_lines,export_final --resume
```

---

## 5. Xử lý overlap & chuẩn hoá master track

Stage `export_final`:
- Xếp từng file `outputs/lines/{shot_id}.wav` vào đúng mốc `start_sec` trong `timeline/shots.csv`.
- Áp fade-in / fade-out nhẹ (`export.fade_ms: 15.0 ms`) để tránh tiếng click/pop.
- Phát hiện mọi đoạn chồng lời (overlap) và ghi chi tiết ra `outputs/mix/overlap_report.json`.
  - `mix_safe` (mặc định): cộng trộn an toàn trên buffer `float64` kèm soft peak limiter.
  - `duck`: tự giảm nhẹ câu trước (`-3.5 dB`) trong vùng overlap để câu sau rõ hơn.
  - `trim_prev`: fade-out câu trước ngay khi câu sau bắt đầu.
- Chuẩn hoá loudness toàn track về **`-16.0 LUFS`** (true peak ceiling **`-1.0 dBFS`**), **không trộn nhạc nền** để tiện căn lip-sync và dựng phim trên Premiere/DaVinci/CapCut.

---

## 6. Lưu ý quan trọng về Điều khoản nền tảng, Bản quyền & Quyền giọng nói

Trước khi thu thập tư liệu hoặc huấn luyện mô hình giọng nói:

1. **Điều khoản nền tảng (YouTube ToS):** Tự động tải nội dung từ YouTube có thể bị giới hạn bởi Điều khoản dịch vụ của nền tảng. Chỉ tải/xử lý các tư liệu mà bạn có quyền sử dụng hợp pháp (tự ghi hình/ghi âm, được cấp phép trực tiếp, hoặc giấy phép phù hợp).
2. **Bản quyền & Quyền sở hữu trí tuệ:** Âm thanh, video stream, talkshow, nhạc nền và SFX đều thuộc bản quyền của chủ sở hữu tương ứng. Không phát tán lại dataset gốc hoặc dùng trái phép trong sản phẩm thương mại.
3. **Quyền nhân thân & Đồng thuận giọng nói (Voice Likeness / Consent):** Dự án này được cấu hình sẵn tên các nhân vật chỉ nhằm minh họa kỹ thuật pipeline cục bộ. **Chỉ huấn luyện và chuyển đổi giọng người thật khi đã có sự đồng ý rõ ràng từ chính chủ sở hữu giọng nói.** Không sử dụng công nghệ tổng hợp/biến đổi giọng để mạo danh, lừa đảo, bôi nhọ, gây hiểu lầm hoặc vi phạm pháp luật hiện hành.
4. **Dán nhãn nội dung AI:** Khi công khai sản phẩm phim AI có sự đồng thuận, nên ghi rõ chú thích về việc sử dụng công nghệ AI lồng tiếng.
