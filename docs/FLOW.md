# audio_module — Pipeline Flow

### Stage 1 — Window Slicing

```
waveform (Dạng sóng âm)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ Cắt thành các cửa sổ chồng lấp (overlapping windows)          │
│                                                               │
│ window_duration = 2.0 s (Có thể cấu hình)                     │
│ window_stride   = 1.0 s (Có thể cấu hình)                     │
│                                                               │
│ [.......window_0.......]                                      │
│              [.........window_1.......]                       │
│                         [.........window_2.......]            │
└───────────────────────────────────────────────────────────────┘
        │
        ▼  Danh sách (start_ts, end_ts, samples)
```

---

### Stage 2 — Per-Window Inference

For **each** window, `AudioPipeline.infer()` executes:

```
window_samples (Mẫu âm thanh cửa sổ)
      │
      ▼
[Resample nếu sr ≠ target_sr] ── librosa (chính) ── scipy (dự phòng)
      │
      ▼
extract_ocsvm_features() (Trích xuất đặc trưng cho OCSVM)
  MFCC(13) + ΔMFCC(13) + Chroma(12) + Spectral(5) = Vector 43 chiều
      │
      ▼
OCSVMModel.predict_gate() (Kiểm tra cổng vào OCSVM)
      │
      ├── score > 0 ──► ocsvm_label = "inlier" (Âm thanh hợp lệ)
      │                         │
      │                         ▼
      │                Xây dựng PCEN spectrogram
      │                (n_mels × target_frames)
      │                         │
      │                         ▼
      │                CNNModel.predict() (Dự đoán bằng CNN)
      │                → probs = [P(noise), P(gasoline)]
      │                         │
      │                         ▼
      │                cnn_confidence = max(probs)
      │                noise_prob     = probs[0]
      │                gasoline_prob  = probs[1]
      │                entropy = -Σ p·log(p) / log(N)  ∈ [0,1]
      │
      └── score ≤ 0 ──► ocsvm_label = "outlier" (Tạp âm/Ngoại lai)
                        cnn_probabilities = [0, 0]
                        cnn_confidence    = 0.0
                        entropy           = 1.0
      │
      ▼
AudioInferenceResult (Kết quả dự đoán âm thanh)
  .ocsvm_label       : "inlier" | "outlier"
  .cnn_probabilities : np.ndarray [số lượng class]
  .noise_prob         : float
  .gasoline_prob      : float
  .cnn_confidence     : float
  .entropy            : float
```

---

### Stage 3 — Aggregation

```
[Danh sách các AudioInferenceResult]
              │
              ▼
aggregate_audio_windows(results) (Gộp kết quả các cửa sổ)

 Lọc các cửa sổ là "inlier" (ocsvm_label == "inlier")
              │
              ├── inlier_count == 0 (Không có cửa sổ nào hợp lệ)
              │       audio_gate  = 0.0
              │       audio_label = "outlier"
              │       cnn_probabilities = uniform [0.5, 0.5]
              │       entropy     = 1.0
              │
              └── inlier_count > 0 (Có cửa sổ hợp lệ)
                      audio_gate  = 1.0
                      audio_label = "inlier"
                      noise_prob        = mean(noise_prob các cửa sổ inlier)
                      gasoline_prob     = mean(gasoline_prob các cửa sổ inlier)
                      cnn_probabilities = mean(probs các cửa sổ inlier)
                      cnn_confidence    = mean(cnn_confidence các cửa sổ inlier)
                      entropy           = mean(entropy các cửa sổ inlier)
              │
              ▼
AggregatedAudio (Dữ liệu âm thanh đã tổng hợp)
  .audio_gate          : float {0.0, 1.0}
  .noise_prob          : float
  .gasoline_prob       : float
  .cnn_probabilities   : np.ndarray
  .cnn_confidence      : float
  .entropy             : float
  .audio_label         : "inlier" | "outlier" | "missing"
```

---

### Stage 4 — Fusion

```
vision_summary (Tóm tắt từ hình ảnh) = {"gasoline": V_gas, "electric": V_elec}
AggregatedAudio (.audio_gate=g, .entropy=H, .cnn_probabilities=[A_noise, A_gas])
                │
                ▼

Ánh xạ xác suất CNN sang các class tương ứng qua class_label_map:
    A_gasoline = cnn_probabilities[vị trí "gasoline"]
    A_noise    = cnn_probabilities[vị trí "noise"]

Công thức cốt lõi (Core formula) cho mỗi class:
┌─────────────────────────────────────────────────────────────────┐
│  S_gasoline = w_V · V_gasoline + w_A · A_gasoline · (1-H) · g   │
│  S_electric = w_V · V_electric + w_A · A_noise    · (1-H) · g   │
└─────────────────────────────────────────────────────────────────┘
  Trong đó:
    w_V = Trọng số hình ảnh (mặc định 0.6)
    w_A = Trọng số âm thanh (mặc định 0.4)
    g   = audio_gate (Cổng âm thanh) ∈ {0.0, 1.0}
    H   = entropy (Độ nhiễu/bối rối) ∈ [0.0, 1.0]

    Khi g = 0.0: Thành phần âm thanh bị loại bỏ → Chỉ quyết định bằng hình ảnh.
    Khi H = 1.0: (1-H) = 0 → Thành phần âm thanh bị loại bỏ.
    Khi H = 0.0: Âm thanh được tính với trọng số tối đa.
    A_noise cao + audio_gate hợp lệ sẽ ủng hộ giả thuyết "xe điện im lặng".

Quy tắc quyết định (Decision rule):
    gap (khoảng cách) = |S_gasoline - S_electric|
    nếu gap < delta          →  "uncertain" (không xác định)
    nếu S_gasoline > S_electric →  "gasoline" (xe xăng)
    còn lại                  →  "electric" (xe điện)

                │
                ▼
FusionResult (Kết quả cuối cùng):
  "final_label"    : Nhãn cuối cùng
  "score_gasoline" : Điểm số xe xăng
  "score_electric" : Điểm số xe điện
```

---

### Sơ đồ luồng hoạt động tổng quát

```
 ┌──────────────┐    ┌──────────────────────────────────────────────┐
 │   waveform   │───►│                AudioEngine                   │
 │  sample_rate │    │                                              │
 └──────────────┘    │  _slice_windows() (Cắt cửa sổ)               │
                     │    │                                         │
                     │    ▼                                         │
                     │  [window_0, window_1, window_2, ...]         │
                     │    │                                         │
                     │    ▼  (cho mỗi cửa sổ)                       │
                     │  AudioPipeline.infer() (Dự đoán)             │
                     │    ├─ extract_ocsvm_features() → OCSVM gate  │
                     │    └─ build_pcen() → CNN.predict()           │
                     │    │                                         │
                     │    ▼                                         │
                     │  [AudioInferenceResult, ...]                 │
                     │    │                                         │
                     │    ▼                                         │
                     │  aggregate_audio_windows() (Tổng hợp)        │
                     │    │                                         │
                     │    ▼                                         │
 ┌──────────────┐    │  AggregatedAudio ──────────────────────────► │
 │vision_summary│───►│                                              │
 └──────────────┘    │  FusionEngine.fuse() (Kết hợp)               │
                     │    │                                         │
                     │    ▼                                         │
                     │  {"final_label", "score_gasoline", ...}      │
                     └──────────────────────────────────────────────┘
```
