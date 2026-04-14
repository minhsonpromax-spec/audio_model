## YAML Loading

```python
from audio_module.config.config import AudioModuleConfig

cfg = AudioModuleConfig.from_yaml("config/production.yaml")
cfg.validate()   # raises ValueError on misconfiguration
```

Integer keys in `class_label_map` are auto-converted from YAML strings.

---


## Validation Rules

`AudioModuleConfig.validate()` raises `ValueError` if:

1. `class_label_map` values do not include both `"gasoline"` and `"noise"`.
2. `w_vision` is outside `[0, 1]`.
3. `w_audio` is outside `[0, 1]`.
4. `delta` is negative.
5. `sample_rate` is ≤ 0.
6. `window_duration` is ≤ 0.

Model file existence is validated at `AudioEngine` construction time
(not in `validate()`), so paths can reference files that will be created later.
