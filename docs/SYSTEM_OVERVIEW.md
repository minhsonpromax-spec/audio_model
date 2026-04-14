# audio_module — System Overview


## Architecture (tương tự file flow, đọc file flow cho dễ nhìn cũng được, không nhất thiết đọc architect này)

```
┌─────────────────────────────────────────────────────────────────┐
│                        AudioEngine (api/)                       │
│                                                                 │
│  infer_audio_event(waveform, sr)  ──►  AggregatedAudio          │
│  fuse_with_vision(vision, audio)  ──►  dict (Kết quả cuối cùng) │
└────────────────┬────────────────────────────────────────────────┘
                 │
      ┌──────────▼──────────┐         ┌──────────────────────────┐
      │    AudioPipeline    │         │       FusionEngine       │
      │    (inference/)     │         │        (fusion/)         │
      │                     │         │                          │
      │  per-window:        │         │  S_gas = wV·Vgas         │
      │  features → OCSVM   │         │        + wA·Agas·(1-H)·g │
      │  ↓ chỉ lấy inlier   │         │  S_elec = wV·Velec       │
      │  PCEN → CNN         │         │        + wA·Anoise·(1-H)·g│
      └──────────┬───────────┘         └──────────────────────────┘
                 │                                   ▲
      ┌──────────▼───────────┐                       │
      │   aggregate_audio_   │         AggregatedAudio ──┘
      │      windows()       │
      │    (aggregation/)    │
      └──────────────────────┘
```

---

## Các thành phần phụ thuộc

### 1. Feature Extractor (`inference/feature_extractor.py`) (trích xuất các đặc trưng)

Convert 1 cái raw biểu đồ sóng âm thành **43-dimensional feature vector** for OCSVM:

| Features        | Count | Method                        |
|-----------------|-------|-------------------------------|
| MFCC            | 13    | mean across time frames       |
| Delta-MFCC      | 13    | first derivative, mean        |
| Chroma STFT     | 12    | mean across time frames       |
| Spectral stats  | 5     | centroid, bandwidth, rolloff, ZCR, RMS |
| **Total**       | **43**|                               |


---

### 2. OCSVM Gate (`inference/ocsvm_model.py`)

**OCSVM là gate, chứ không phải dùng để tính trọng số**

One-Class SVM được huấn luyện dựa trên những mẫu ví dụ về xe xăng.  
Nó trả lời 1 câu hỏi : *"Does this window sound like an engine?"*

- Score > 0 → `"inlier"` — audio is valid engine sound → proceed to CNN.
- Score ≤ 0 → `"outlier"` — audio is noise, silence, speech, etc. → skip CNN.

---

### 3. CNN Classifier (`inference/cnn_model.py`)

**Why CNN = classifier, not gate.**

Model CNN được train trên 2 tập: gas và noise. nó sẽ đưa ra label, confidence và entropy. 
chỉ những thông tin này, và từ classify bên vision mới được đưa vào tính trọng số fusion.

PCEN và spatialattention sẽ được sử dụng để tăng độ chính xác

---

### 4. Audio Pipeline (`inference/audio_pipeline.py`)

Orchestrates per-window inference:

1. Làm phẳng mảng dữ liệu và thay đổi tần số lấy mẫu (sample_rate) nếu cần (sử dụng librosa làm thư viện chính, scipy là phương án dự phòng).
2. Trích xuất đặc trưng 43 chiều → đưa qua OCSVM gate (cổng gác).
3. (Nếu là dữ liệu hợp lệ): Xây dựng biểu đồ phổ PCEN spectrogram 
→ đưa vào mạng CNN → tính toán độ nhiễu thông tin (entropy).
4. If outlier (Nếu là dữ liệu ngoại lai): Trả về các giá trị bằng 0 / gán thẳng giá trị entropy = 1.0 ngay lập tức.
(entropy = 1 nghĩa là dữ liệu này sẽ không có giá trị khi tính fusion nữa)

---

### 5. Aggregation (`aggregation/audio_aggregation.py`)

**Why?**

Một lượt xe đi ngang qua sẽ tạo ra vài giây âm thanh. Việc chia nhỏ thành các cửa sổ ngắn (windows) 
và tổng hợp lại giúp giảm độ nhạy với nhiễu, đồng thời giúp kết quả ổn định hơn trước các tạp âm 
nhất thời (transient artifacts) xuất hiện trong bất kỳ cửa sổ đơn lẻ nào.

Rules:
- Gate (`audio_gate`) = 1.0 if **ít nhất một** 1 đoạn là inlier.
- `cnn_probabilities` = Là giá trị trung bình theo từng phần tử (element-wise mean) 
của xác suất từng lớp (per-class probabilities) chỉ tính từ các cửa sổ inlier.
- `entropy` = Là giá trị trung bình của entropy từ các cửa sổ inlier; gán bằng 1.0 nếu không tồn tại cửa sổ inlier nào.
Result: Đảm bảo không phụ thuộc vào thứ tự (order-independent)

---



## Dependencies

| Package     | Minimum version | 
|-------------|-----------------|
| numpy       | 1.24            | 
| librosa     | 0.10            |
| scipy       | 1.10            | 
| joblib      | 1.3             | 
| tensorflow  | 2.13            | 
| pyyaml      | 6.0             | 
