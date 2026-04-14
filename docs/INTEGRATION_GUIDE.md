# audio_module — Integration Guide

## Yêu cầu

```
pip install numpy librosa scipy joblib tensorflow pyyaml
```


---

## Inputs

### 1. Model files

| File                    | Format       | Description                        |
|-------------------------|--------------|------------------------------------|
| `ocsvm_pipeline.pkl`    | joblib       | Fitted sklearn Pipeline (OCSVM)    |
| `cnn_classifier.h5`     | Keras .h5    | Two-class CNN (`noise` vs `gasoline`) with SpatialAttentionBlock |

### 2. Waveform

```python
waveform    : np.ndarray   # shape (N,) — mono float32 
sample_rate : int          # cụ thể là 16000 Hz
```

nếu đưa vào 2 kênh stereo thì cx có hàm convert sẵn rồi

### 3. Vision Summary -> để tính điểm phần phân loại

```python
vision_summary = {
    "gasoline": float,   # score in [0, 1]
    "electric": float,   # score in [0, 1]
}
```

---


## Minimal Usage

```python
from audio_module import AudioEngine, AudioModuleConfig

# 1. Configure
cfg = AudioModuleConfig(
    ocsvm_model_path="models/ocsvm_pipeline.pkl",
    cnn_model_path="models/cnn_classifier.h5",
    class_label_map={0: "noise", 1: "gasoline"},  # must match CNN output order
    sample_rate=16000,
    w_vision=0.6,
    w_audio=0.4,
    delta=0.20,
)

# 2. Create engine (loads models once)
engine = AudioEngine(cfg)

# 3. Run — end-to-end
import numpy as np
waveform = np.load("audio_segment.npy")  # convert audio thành waveform trước rồi mới đưa vào pipeline audio

result = engine.process(
    waveform=waveform,
    sample_rate=16000,
    vision_summary={"gasoline": 0.72, "electric": 0.28},
)

print(result)
```

---

## Silent Electric Semantics

Mạng CNN không được huấn luyện trên âm thanh của xe điện. Nó chỉ thực hiện dự đoán hai lớp:

noise (nhiễu): Các âm thanh không phải máy xăng / tiếng môi trường / hoặc tiếng động cơ cực yếu.

gasoline (xe xăng): Tiếng động cơ xe xăng rõ rệt.

Do đó, bộ kết hợp (Fusion) sẽ diễn giải các bằng chứng về xe điện dựa trên:

Điểm số hình ảnh cho xe điện (vision-electric) cao, cộng với

Xác suất lớp noise từ mạng CNN cao trong một bối cảnh âm thanh hợp lệ (nghĩa là cổng audio_gate = 1).

Đây là lý do tại sao score_electric vẫn đóng vai trò là điểm số phân loại nhiên liệu, mặc dù thực tế "dưới nắp ca-pô" (về mặt kỹ thuật), hệ thống đang sử dụng kênh dự đoán noise của CNN làm bằng chứng ngoại phạm (không phải xe xăng).

---

## Loading Config from YAML

```python
from audio_module import AudioEngine

engine = AudioEngine.from_yaml("config/my_config.yaml")
```

See `config/config.example.yaml` for all available keys.

---





# thích hợp dùng để debug
## Two-Step Usage (Inspect Audio First)

Useful when you want to log or inspect the audio summary before fusing:

```python
from audio_module import AudioEngine, AudioModuleConfig
from audio_module.aggregation import AggregatedAudio

engine = AudioEngine(cfg)

# Step 1: audio only
audio_result: AggregatedAudio = engine.infer_audio_event(
    waveform=waveform,
    sample_rate=16000,
    event_timestamp=42.5,   # optional: seconds into the source file
)

print(f"gate={audio_result.audio_gate}")
print(f"label={audio_result.audio_label}")
print(f"cnn_conf={audio_result.cnn_confidence:.3f}")
print(f"entropy={audio_result.entropy:.3f}")
print(f"class_probs={audio_result.cnn_probabilities}")

# Step 2: fuse
output = engine.fuse_with_vision(
    vision_summary={"gasoline": 0.65, "electric": 0.35},
    audio_result=audio_result,
)
print(output["final_label"])
```

---

## No Audio Signal Available

If no audio is available (e.g. audio extraction failed), pass an empty array:

```python
import numpy as np
audio_result = engine.infer_audio_event(np.array([]), sample_rate=16000)
# audio_result.audio_gate  == 0.0
# audio_result.audio_label == "missing"

output = engine.fuse_with_vision(
    vision_summary={"gasoline": 0.8, "electric": 0.2},
    audio_result=audio_result,
)
# fusion falls back to vision-only scoring
```

---

## Expected Outputs

### `infer_audio_event()` → `AggregatedAudio`

| Field                | Type           | Description                                         |
|----------------------|----------------|-----------------------------------------------------|
| `audio_gate`         | float          | 1.0 = usable audio, 0.0 = no inlier windows        |
| `cnn_confidence`     | float          | Mean max-probability across inlier windows          |
| `cnn_probabilities`  | np.ndarray     | Mean per-class probabilities (inlier windows only)  |
| `entropy`            | float          | Mean normalized entropy; 1.0 if no inlier           |
| `audio_label`        | str            | `"inlier"` / `"outlier"` / `"missing"`              |
| `num_windows`        | int            | Total windows processed                             |
| `num_inlier_windows` | int            | Windows that passed OCSVM gate                      |

### `fuse_with_vision()` → `dict`

| Key              | Type  | Description                                   |
|------------------|-------|-----------------------------------------------|
| `final_label`    | str   | `"gasoline"` / `"electric"` / `"uncertain"`   |
| `score_gasoline` | float | Weighted fusion score for gasoline            |
| `score_electric` | float | Weighted fusion score for electric (uses CNN `noise` evidence) |
| `audio_gate`     | float | Passed through from `AggregatedAudio`         |
| `entropy`        | float | Passed through from `AggregatedAudio`         |

---

## Error Handling

| Exception       | When                                              | Resolution                                |
|-----------------|---------------------------------------------------|-------------------------------------------|
| `FileNotFoundError` | Model path doesn't exist                      | Check `ocsvm_model_path` / `cnn_model_path` |
| `ValueError`    | `class_label_map` missing "gasoline" or "noise"   | Update config                             |
| `KeyError`      | `vision_summary` missing required key             | Ensure dict has both keys                 |
| `ImportError`   | TensorFlow not installed                          | `pip install tensorflow`                  |

All per-window inference exceptions are caught and logged; they do not
propagate to the caller.  A failed window is silently skipped.

---

## Thread Safety

`AudioEngine` is **not thread-safe**.  For multi-threaded use:

```python
# Option A: one engine per thread
import threading

def worker(waveform, sr, vision):
    local_engine = AudioEngine(cfg)   # load models once per thread
    return local_engine.process(waveform, sr, vision)

# Option B: external lock
lock = threading.Lock()

def worker(waveform, sr, vision):
    with lock:
        return shared_engine.process(waveform, sr, vision)
```
