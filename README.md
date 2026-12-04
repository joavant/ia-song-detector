# IA_Song_Detector — Codec-Robust AI Music Detection & Knowledge Distillation

**IA_Song_Detector** is a deep learning system that distinguishes AI-generated songs (Suno, Udio, MusicGen, and related neural audio models) from human-created music. Built by [Joachim](https://github.com/joavant), the project pairs an **anti-shortcut audio training pipeline** with **Knowledge Distillation**, compressing an `11.17M`-parameter Teacher network down to lightweight Student architectures (`4.01M`, `927k`, and `116k` parameters) capable of real-time CPU inference in a few milliseconds per clip. This is the link to the **[dataset](https://huggingface.co/datasets/jojomoi-meme/IA_Humain_music)**.

---

## Key Highlights

- **98.21% Held-Out Test Accuracy** — Achieved by the distilled `EfficientNet-B0` student (`4.01M` parameters), outperforming both standalone training (`97.69%`) and the `11.17M` `ResNet-18` Teacher (`98.12%`).
- **12× to 96× Model Compression** — Distilled `MobileNetV3-Small` (`927k` parameters) retains **`0.9943` ROC-AUC** (a loss of only `0.0008` AUC vs. the Teacher), while the custom depthwise-separable **`TinyCNN`** shrinks the model to **`116k` parameters (~470 KB)** with **95.0% accuracy** and **~6.96 ms/clip** CPU latency.
- **Verified Codec Invariance** — Test ROC-AUC remains virtually unchanged when audio is passed through a full YouTube-style loudness and lossy re-encoding pipeline (`0.9951` raw AUC vs. `0.9946` re-encoded AUC).
- **11,699-Track Dataset (165+ Hours / ~40 GB)** — Balanced across `5,929` human recordings and `5,770` AI tracks spanning multiple generations of neural music synthesizers.

---

## Solving the Shortcut Problem in AI Audio Detection

Standard CNN classifiers trained on raw audio datasets frequently achieve artificially high validation scores by exploiting **dataset artifacts** rather than genuine generative synthesis traces:

1. **Codec & High-Frequency Cutoff Bias:** AI tracks scraped from web platforms often carry specific MP3, AAC, or Opus spectral cutoffs (`11–16 kHz`), quantization noise, or pre-echo artifacts that differ from clean human studio datasets.
2. **Loudness & Mastering Bias:** Commercial AI music generators normalize output loudness aggressively compared to unmastered or diverse human recordings.

### How `IA_Song_Detector` Eliminates Both Shortcuts

1. **Symmetric Dual-Cache YouTube Pipeline (`18 GB` FP16 RAM Caches):**  
   Every `12 s` training segment is stored twice:
   - **Cache A (Original):** Decoded `32 kHz` mono waveform.
   - **Cache B (Codec-Degraded):** The exact same segment processed through `ffmpeg` EBU R128 loudness normalization (`loudnorm=I=-14:TP=-1.5:LRA=11`) followed by real lossy encoding and decoding across **MP3** (`libmp3lame` 64–160 kbps), **AAC** (`96–128 kbps`), and **Opus** (`libopus` 64–128 kbps).  
   During training, both Human and AI classes are sampled from Cache B with probability `p = 0.5`. Model checkpoints are selected exclusively on the **mean validation ROC-AUC across both raw and codec-degraded splits**.

2. **Waveform RMS Normalization (`-20.0 dBFS`):**  
   Prior to spectrogram extraction—in training, evaluation, and live inference—every `8.0 s` audio window is normalized to a fixed `-20.0 dBFS` root-mean-square level, neutralizing global volume differences.

3. **Vectorized On-GPU Augmentations:**  
   Each batch undergoes stochastic gain shifts (`±6 dB`), FFT brickwall low-pass (`6–15 kHz`) and high-pass (`20–200 Hz`) filtering, streaming resample round-trips (`8–22.05 kHz`), additive noise (`15–40 dB` SNR), pitch/tempo scaling (`±10%`), **SpecAugment** time/frequency masking, **Mixup** (`α = 0.2`), and label smoothing (`0.05`).

---

## Audio Representation & Model Architectures

### Signal Processing Frontend
| Parameter | Value |
| :--- | :--- |
| Sample Rate | `32,000 Hz` (Mono) |
| Analysis Window | `8.0 s` (`256,000` samples per clip) |
| Waveform Normalization | `-20.0 dBFS` RMS (`clamp [-1, 1]`) |
| Spectrogram | Log-Power Mel-Spectrogram (`AmplitudeToDB`) |
| FFT / Hop / Mel Bins | `n_fft = 1024` · `hop_length = 256` · `n_mels = 128` (`20–16,000 Hz`) |
| Feature Scaling | Per-clip zero-mean, unit-variance standardization |

### Teacher & Student Model Family
- **`ResNet-18` (Teacher — `11.17M` params):** Mono-adapted first convolution (`1 × 64`, `7×7`) + dropout classification head.
- **`EfficientNet-B0` (Distilled Student — `4.01M` params):** Squeeze-and-excitation inverted residual blocks (`3×` smaller than Teacher).
- **`MobileNetV3-Small` (Distilled Student — `927k` params):** Lightweight mobile architecture (`12×` smaller than Teacher) offering an optimal accuracy-to-size trade-off.
- **`TinyCNN` (Distilled Ultra-Light Student — `116k` params):** Custom architecture built from a `3×3` conv stem followed by 4 MobileNet-style depthwise-separable convolution blocks (`DSConv`: `32 → 64 → 128 → 256 → 256`), global average pooling, and a single linear logit head (`~470 KB` FP32 checkpoint).

---

## Experimental Results

All models were evaluated on the strictly held-out test split of **1,170 tracks** (`593` Human / `577` AI) under both **Original** and **YouTube-Codec Re-encoded** conditions.

### 1. Teacher vs. Distilled Students Benchmark (`n = 1,170` Test Songs)

| Architecture | Role | Parameters | Compression | Test ROC-AUC | Codec ROC-AUC | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | Teacher | `11.17M` | `1×` | `0.9951` | `0.9946` | `98.12%` |
| **EfficientNet-B0** | Distilled Student | `4.01M` | `2.8×` | `0.9933` | `0.9925` | **`98.21%`** *(vs. 97.69% standalone)* |
| **MobileNetV3-Small** | Distilled Student | `927k` | `12.0×` | **`0.9943`** | **`0.9938`** | `97.44%` |
| **TinyCNN (Custom DSConv)** | Distilled Student | `116k` | `96.4×` | — | — | `95.00%` *(6.96 ms/clip CPU)* |

> **Codec Robustness Takeaway:** Across every architecture, passing unseen test songs through `-14 LUFS` loudness normalization and lossy MP3/AAC/Opus codecs alters ROC-AUC by **less than `0.0008`**, confirming that predictions rely on intrinsic musical and spectral synthesis patterns rather than file encoding artifacts.

### 2. Detection Performance by AI Music Source (Test Split)

| AI Source Subset | Test Samples | ROC-AUC vs. Human | Detection Rate (`p > 0.5`) |
| :--- | :---: | :---: | :---: |
| **SONICS (Suno & Udio)** | `259` | `0.9999` | `100.0%` |
| **FakeMusicCaps (5 Generative Models)** | `235` | `0.9998` | `100.0%` |
| **In-the-Wild YouTube (Recent Suno v4+ & Udio)** | `83` | `0.9675` | `81.9%` |

---

## Live Inference Pipeline

When a full-length song (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.opus`) is submitted to the detector:

1. **Decoding:** `ffmpeg` converts the input stream to `32,000 Hz` 16-bit mono PCM.
2. **Multi-Window Slicing:** Up to `8` evenly spaced `8.0 s` windows are extracted across the non-silent body of the track.
3. **Batch Inference:** Each window is independently RMS-normalized to `-20.0 dBFS`, transformed into a normalized `128 × 1001` log-Mel spectrogram, and evaluated in a single batch pass through the selected checkpoint (or across all loaded Teacher and Student models simultaneously in **Compare** mode).
4. **Aggregation:** The API returns both the track-level AI probability (mean across windows) and individual `8.0 s` segment scores for timeline inspection.

---

## Programmatic API Usage

The Gradio backend exposes a `/predict` endpoint compatible with `@gradio/client` in JavaScript and Python.

### JavaScript (`@gradio/client`)
```javascript
import { Client, handle_file } from "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js";

const app = await Client.connect("joavant/ia-song-detector");
// Second argument: "resnet18" | "efficientnet_b0" | "mobilenetv3_small" | "tinycnn" | "compare"
const result = await app.predict("/predict", [handle_file(audioFile), "compare"]);
console.log(result.data[0]);
```

### Training & Distillation CLI
```bash
# 1. Train the Teacher model with dual-cache codec robustness
python3 03_train.py --model resnet18 --data dataset --epochs 40 --batch 32 --out runs/teacher_resnet18

# 2. Distill into lightweight Student architectures
python3 07_distill.py --teacher runs/teacher_resnet18/best_model.pt --student efficientnet_b0 --epochs 150 --out runs/efficientnet_b0_distill
python3 07_distill.py --teacher runs/teacher_resnet18/best_model.pt --student mobilenetv3_small --epochs 150 --out runs/mobilenetv3_small_distill
python3 07_distill.py --teacher runs/teacher_resnet18/best_model.pt --student tinycnn --epochs 150 --out runs/tinycnn_distill
```

---

## Author

Designed, trained, and engineered by **[Joachim](https://github.com/joavant)**.
