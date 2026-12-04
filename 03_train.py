#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03 - ENTRAÎNEMENT du détecteur IA vs Humain — version TOUT-GPU + ROBUSTESSE CODEC
     (RTX 4060 8 Go VRAM / 32 Go RAM)

PRINCIPE : zéro goulot CPU.
  1. CACHE A (original) : chaque chanson -> segment de 12 s fp16 en RAM.
  2. CACHE B (codec)    : le MÊME segment passé par un VRAI pipeline YouTube-like
     (loudnorm -14 LUFS + vrai codec ffmpeg mp3/aac/opus 64-160 kbps + décodage).
     Construit UNE seule fois (~10-20 min, 8 workers ffmpeg), rechargé ensuite.
     -> appliqué aux DEUX classes : le codec cesse d'être un indice discriminant.
  3. À l'entraînement, chaque échantillon est tiré du cache A ou B (proba --p_codec).
  4. Normalisation RMS (-20 dBFS) de la forme d'onde AVANT augmentations et Mel,
     en train comme en éval -> le niveau/mastering n'est plus un raccourci.
  5. TOUT le reste tourne sur GPU : crop aléatoire, gain, lowpass FFT,
     ré-échantillonnage, bruit, pitch/tempo, Mel, SpecAugment, mixup, modèle.
  6. Sélection du meilleur modèle sur la MOYENNE des AUC val (original + codec)
     -> on garde le modèle le plus ROBUSTE, pas le plus sur-ajusté au dataset brut.

  -> GPU ~95 %, ~15-25 s/epoch, teacher prêt en ~10-20 min (hors caches).

RAM : 2 caches fp16 de 12 s ~= 1.5 Mo/fichier. 10 000 fichiers -> ~15 Go. OK en 32 Go.

Architectures (--model) :
  resnet18 (11.2 M, défaut, meilleur teacher) | efficientnet_b0 (5.3 M)
  mobilenetv3_small (2.5 M) | tinycnn (~0.12 M, custom depthwise-séparable)

Exemple :
    python3 03_train.py --model efficientnet_b0 --data dataset --epochs 400 --batch 32 --out runs/efficientnet_b0 && python3 03_train.py --model mobilenetv3_small --data dataset --epochs 400 --batch 32 --out runs/mobilenetv3_small ; python3 07_distill.py --teacher runs/teacherv6/best_model.pt --student efficientnet_b0 --epochs 150 --out runs/efficientnet_b0_distill ; python3 07_distill.py --teacher runs/teacherv6/best_model.pt --student mobilenetv3_small --epochs 150 --out runs/mobilenetv3_small_distill
"""
import argparse
import json
import random
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from torchvision import models
from tqdm import tqdm

# ---------------- Constantes audio ----------------
SR = 32000
N_FFT, HOP, N_MELS = 1024, 256, 128
F_MIN, F_MAX = 20, 16000
AUDIO_EXT = {".wav", ".mp3"}  # fichiers audio réels uniquement — JAMAIS de MIDI
MODELS = ["resnet18", "efficientnet_b0", "mobilenetv3_small", "tinycnn"]

# Vrais codecs ffmpeg pour le cache B (pipeline YouTube-like).
# Les artefacts réels (quantification spectrale, pré-écho, bande passante Opus/AAC)
# ne sont PAS reproductibles par un simple lowpass FFT.
CODECS = [
    ("libmp3lame", "64k"), ("libmp3lame", "96k"), ("libmp3lame", "128k"), ("libmp3lame", "160k"),
    ("aac", "96k"), ("aac", "128k"),
    ("libopus", "64k"), ("libopus", "96k"), ("libopus", "128k"),
]
RMS_TARGET_DB = -20.0  # cible de la normalisation RMS de la forme d'onde


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------- Normalisation RMS (train, éval ET prédiction) ----------------
def rms_normalize(wav: torch.Tensor, target_db: float = RMS_TARGET_DB) -> torch.Tensor:
    """Ramène chaque échantillon du batch à un RMS cible (-20 dBFS par défaut).
    wav : [..., 1, T]. Le niveau global n'est plus un indice de classe."""
    rms = wav.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    gain = 10.0 ** (target_db / 20.0) / rms
    return (wav * gain).clamp(-1, 1)


# ---------------- Chargement audio (utilisé UNE fois pour construire le cache) ----------------
def load_audio(path: Path, max_sec: int = 1800):
    """Charge un fichier audio (wav/mp3), avec repli ffmpeg plafonné à max_sec."""
    try:
        return torchaudio.load(str(path))
    except Exception:
        import os
        tmp = Path(tempfile.gettempdir()) / f"cache_tmp_{os.getpid()}_{path.stem}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-t", str(max_sec),
                        "-ac", "1", "-ar", str(SR), str(tmp)], check=True)
        return torchaudio.load(str(tmp))


def load_segment(path: Path, L_target: int, train: bool = True):
    """Charge un segment de ~L_target échantillons (à SR) sans décoder tout le fichier."""
    try:
        info = torchaudio.info(str(path))
        n, sr = info.num_frames, info.sample_rate
        if n > 0 and sr > 0:
            if n > sr * 1800:
                n = sr * 1800  # en-tête aberrante : on plafonne
            need = int(L_target * sr / SR) + 1
            if n > need:
                start = random.randint(0, n - need) if train else (n - need) // 2
                wav, sr2 = torchaudio.load(str(path), frame_offset=start, num_frames=need)
                if wav.numel() > 0:
                    return wav, sr2
    except Exception:
        pass
    return load_audio(path)


# ---------------- Dataset -> cache fp16 en RAM ----------------
def collect_items(data: Path):
    items = ([(p, 0) for p in sorted((data / "human").rglob("*"))
              if p.suffix.lower() in AUDIO_EXT] +
             [(p, 1) for p in sorted((data / "ai").rglob("*"))
              if p.suffix.lower() in AUDIO_EXT])
    return items


def build_or_load_cache(items, cache_path: Path, cache_sec: float):
    """Cache [N, 1, T] fp16 en RAM. Reconstruit si la liste de fichiers a changé."""
    T = int(SR * cache_sec)
    files = [str(p) for p, _ in items]
    if cache_path.exists():
        try:
            c = torch.load(cache_path, map_location="cpu", weights_only=False)
            if c.get("files") == files and c.get("cache_sec") == cache_sec:
                print(f"[INFO] Cache chargé ({cache_path.name}) : "
                      f"{c['wavs'].shape}, {c['wavs'].nbytes/1e9:.1f} Go")
                return c["wavs"]
            print("[INFO] Dataset modifié -> reconstruction du cache...")
        except Exception as e:
            print(f"[WARN] Cache illisible ({e}) -> reconstruction...")

    N = len(items)
    wavs = torch.empty((N, 1, T), dtype=torch.float16)
    errors = 0
    for i, (p, _) in enumerate(tqdm(items, desc="Construction du cache (1 seule fois)")):
        try:
            wav, sr = load_segment(p, T, train=True)
            wav = wav.mean(0, keepdim=True)
            if sr != SR:
                wav = torchaudio.functional.resample(wav, sr, SR)
            n = wav.shape[1]
            if n < T:
                wav = torch.nn.functional.pad(wav, (0, T - n))
            wavs[i, 0] = wav[0, :T].clamp(-1, 1).half()
        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"\n[WARN] {p.name} ignoré ({e})")
    if errors:
        print(f"[WARN] {errors} fichiers illisibles -> mis à zéro dans le cache")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"wavs": wavs, "files": files, "cache_sec": cache_sec}, cache_path)
    print(f"[INFO] Cache sauvegardé : {cache_path} ({wavs.nbytes/1e9:.1f} Go)")
    return wavs


# ---------------- Cache B : vrai codec + loudnorm (pipeline YouTube-like) ----------------
def _codec_roundtrip_one(seg_f32: torch.Tensor, idx: int, tmpdir: Path) -> torch.Tensor:
    """Segment [1,T] fp32 -> loudnorm -14 LUFS + vrai codec (choix déterministe
    par idx) + décodage 32 kHz mono -> [1,T] fp32."""
    T = seg_f32.shape[1]
    codec, bitrate = random.Random(1_000_003 * idx + 7).choice(CODECS)
    ext = {"libmp3lame": "mp3", "aac": "m4a", "libopus": "opus"}[codec]
    raw = tmpdir / f"{idx}_raw.wav"
    enc = tmpdir / f"{idx}_enc.{ext}"
    dec = tmpdir / f"{idx}_dec.wav"
    torchaudio.save(str(raw), seg_f32, SR, encoding="PCM_S", bits_per_sample=16)
    enc_sr = "48000" if codec == "libopus" else str(SR)  # opus n'accepte pas 32 kHz
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw),
                    "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",  # normalisation YouTube
                    "-ar", enc_sr, "-ac", "1", "-c:a", codec, "-b:a", bitrate,
                    str(enc)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(enc),
                    "-ac", "1", "-ar", str(SR), str(dec)], check=True)
    wav, _ = torchaudio.load(str(dec))
    wav = wav.mean(0, keepdim=True)
    if wav.shape[1] < T:
        wav = torch.nn.functional.pad(wav, (0, T - wav.shape[1]))
    for f in (raw, enc, dec):
        f.unlink(missing_ok=True)
    return wav[:, :T]


def build_or_load_codec_cache(wavs: torch.Tensor, files, cache_path: Path,
                              cache_sec: float, workers: int = 8):
    """Cache B [N, 1, T] fp16 : chaque segment du cache A ré-encodé par un vrai
    codec + loudnorm. Construit en parallèle (ffmpeg), UNE seule fois."""
    if cache_path.exists():
        try:
            c = torch.load(cache_path, map_location="cpu", weights_only=False)
            if c.get("files") == files and c.get("cache_sec") == cache_sec:
                print(f"[INFO] Cache codec chargé ({cache_path.name}) : "
                      f"{c['wavs'].shape}, {c['wavs'].nbytes/1e9:.1f} Go")
                return c["wavs"]
            print("[INFO] Dataset modifié -> reconstruction du cache codec...")
        except Exception as e:
            print(f"[WARN] Cache codec illisible ({e}) -> reconstruction...")

    N = wavs.shape[0]
    out = torch.empty_like(wavs)
    failed = []
    with tempfile.TemporaryDirectory() as t:
        tmpdir = Path(t)

        # IMPORTANT : le worker écrit DIRECTEMENT dans `out[i]` (fp16) et ne
        # retourne que l'indice. Si on retournait le tenseur fp32, la liste de
        # futures retiendrait ~1.5 Mo x N (~16 Go) -> OOM-kill du processus.
        def work(i):
            out[i] = _codec_roundtrip_one(wavs[i].float(), i, tmpdir).clamp(-1, 1).half()
            return i

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(work, i): i for i in range(N)}
            for fut in tqdm(as_completed(futs), total=N,
                            desc="Cache codec loudnorm+mp3/aac/opus (1 seule fois)"):
                try:
                    fut.result()
                except Exception as e:
                    failed.append(futs[fut])
                    if len(failed) <= 5:
                        print(f"\n[WARN] ré-encodage échoué ({e}) -> segment original gardé")
    if failed:
        # repli : les segments en échec reprennent la version originale
        idx = torch.tensor(failed)
        out[idx] = wavs[idx]
        print(f"[WARN] {len(failed)} ré-encodages en échec -> version originale conservée")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"wavs": out, "files": files, "cache_sec": cache_sec}, cache_path)
    print(f"[INFO] Cache codec sauvegardé : {cache_path} ({out.nbytes/1e9:.1f} Go)")
    return out


def split_indices(labels: torch.Tensor):
    idx = np.arange(len(labels))
    tr, tmp = train_test_split(idx, test_size=0.2, stratify=labels.numpy(), random_state=42)
    va, te = train_test_split(tmp, test_size=0.5,
                              stratify=labels.numpy()[tmp], random_state=42)
    return (torch.tensor(tr), torch.tensor(va), torch.tensor(te))


def batches(idx: torch.Tensor, bs: int, shuffle: bool):
    perm = idx[torch.randperm(len(idx))] if shuffle else idx
    stop = len(perm) - (len(perm) % bs) if shuffle else len(perm)
    for i in range(0, stop, bs):
        yield perm[i:i + bs]


# ---------------- Augmentations 100 % GPU (vectorisées par batch) ----------------
def _fft_lowpass(wav: torch.Tensor, cutoffs: torch.Tensor) -> torch.Tensor:
    """Brickwall lowpass par échantillon via FFT : simule un ré-encodage mp3/aac."""
    B, _, T = wav.shape
    freqs = torch.fft.rfftfreq(T, 1.0 / SR, device=wav.device).unsqueeze(0)  # [1, F]
    X = torch.fft.rfft(wav.squeeze(1), dim=-1)
    X = X * (freqs < cutoffs).float()
    return torch.fft.irfft(X, n=T, dim=-1).unsqueeze(1)


def gpu_augment(wav: torch.Tensor, L: int) -> torch.Tensor:
    """Toutes les augmentations sur GPU. wav : [B, 1, T_cache] fp32 -> [B, 1, L]."""
    B, _, T = wav.shape
    dev = wav.device

    # Gain +/-6 dB (par échantillon)
    g = torch.empty(B, 1, 1, device=dev).uniform_(-6, 6)
    wav = wav * torch.pow(10.0, g / 20.0)

    r = random.random()
    if r < 0.25:  # compression mp3/aac simulée (cutoff 6-15 kHz, par échantillon)
        cut = torch.empty(B, 1, device=dev).uniform_(6000, 15000)
        wav = _fft_lowpass(wav, cut)
    elif r < 0.40:  # aller-retour de ré-échantillonnage (pertes type streaming)
        # NB : interpolation linéaire (pas torchaudio.resample dont la table de filtres
        # sinc peut exploser en VRAM pour certains ratios)
        down = random.choice([8000, 11025, 16000, 22050])
        small = torch.nn.functional.interpolate(
            wav, size=max(1, int(T * down / SR)), mode="linear", align_corners=False)
        wav = torch.nn.functional.interpolate(small, size=T, mode="linear",
                                              align_corners=False)

    if random.random() < 0.20:  # coupe-bas (rumble) via FFT
        cut = random.uniform(20, 200)
        freqs = torch.fft.rfftfreq(T, 1.0 / SR, device=dev)
        X = torch.fft.rfft(wav.squeeze(1), dim=-1)
        X = X * (freqs.unsqueeze(0) > cut).float()
        wav = torch.fft.irfft(X, n=T, dim=-1).unsqueeze(1)

    if random.random() < 0.30:  # bruit de fond, SNR 15-40 dB (par échantillon)
        snr = torch.empty(B, 1, 1, device=dev).uniform_(15, 40)
        sig_p = wav.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        noise_p = sig_p / torch.pow(10.0, snr / 10.0)
        wav = wav + torch.randn_like(wav) * noise_p.sqrt()

    if random.random() < 0.25:  # pitch/tempo ±10 % (interpolation linéaire : jamais d'OOM)
        f = random.uniform(0.9, 1.1)
        new_T = max(1, int(T * f))
        wav = torch.nn.functional.interpolate(wav, size=new_T, mode="linear",
                                              align_corners=False)
        wav = torch.nn.functional.pad(wav, (0, max(0, T - wav.shape[-1])))[..., :T]

    # Crop aléatoire par échantillon (gather vectorisé sur GPU)
    max_off = T - L
    if max_off > 0:
        off = torch.randint(0, max_off + 1, (B, 1), device=dev)
        idx = off + torch.arange(L, device=dev).unsqueeze(0)      # [B, L]
        wav = torch.gather(wav.squeeze(1), 1, idx).unsqueeze(1)
    return wav.clamp(-1, 1)


def center_crop(wav: torch.Tensor, L: int) -> torch.Tensor:
    T = wav.shape[-1]
    if T <= L:
        return torch.nn.functional.pad(wav, (0, L - T))
    s = (T - L) // 2
    return wav[..., s:s + L]


# ---------------- Frontend Mel sur GPU ----------------
class MelFrontend(nn.Module):
    """Mel-spectrogramme + SpecAugment + normalisation, 100 % GPU par batch."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR, n_fft=N_FFT, hop_length=HOP,
            n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX, power=2.0)
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    def forward(self, wav: torch.Tensor, train: bool = False) -> torch.Tensor:
        spec = self.to_db(self.mel(wav.float()))      # [B, 1, n_mels, T] fp32
        if train:  # SpecAugment : 2 masques fréquence + 2 masques temps / échantillon
            for i in range(spec.shape[0]):
                fill = spec[i].min()
                for _ in range(2):
                    f = random.randint(1, 16)
                    f0 = random.randint(0, N_MELS - f)
                    spec[i, :, f0:f0 + f, :] = fill
                    t = random.randint(1, 64)
                    t0 = random.randint(0, spec.shape[-1] - t)
                    spec[i, :, :, t0:t0 + t] = fill
        mean = spec.mean(dim=(2, 3), keepdim=True)
        std = spec.std(dim=(2, 3), keepdim=True)
        return (spec - mean) / (std + 1e-6)


# ---------------- Modèles ----------------
class DSConv(nn.Module):
    """Convolution depthwise-séparable (style MobileNet) : très peu de paramètres."""

    def __init__(self, cin, cout, stride=2):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


class TinyCNN(nn.Module):
    """~0.12 M paramètres : stem + 4 blocs DSConv + pooling global.
    Conçu pour battre SpecTTTra-γ (~0.7 M) en taille à performance comparable."""

    def __init__(self, widths=(32, 64, 128, 256, 256)):
        super().__init__()
        w = widths
        self.stem = nn.Sequential(
            nn.Conv2d(1, w[0], 3, 2, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(
            DSConv(w[0], w[1]), DSConv(w[1], w[2]), DSConv(w[2], w[3]), DSConv(w[3], w[4]))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(w[4], 1))

    def forward(self, x):
        return self.head(self.pool(self.blocks(self.stem(x))).flatten(1))


def build_model(arch: str = "resnet18") -> nn.Module:
    """Construit le modèle ; les convs d'entrée ImageNet sont adaptées au mono-canal."""
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        w = m.conv1.weight.data
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        m.conv1.weight.data = w.mean(1, keepdim=True)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
        return m
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, old.out_channels, 3, 2, 1, bias=False)
        m.features[0][0].weight.data = old.weight.data.mean(1, keepdim=True)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
        return m
    if arch == "mobilenetv3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        old = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, old.out_channels, 3, 2, 1, bias=False)
        m.features[0][0].weight.data = old.weight.data.mean(1, keepdim=True)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(576, 1))
        return m
    if arch == "tinycnn":
        return TinyCNN()
    raise ValueError(f"Architecture inconnue : {arch} (choix : {MODELS})")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def bench_latency(model: nn.Module, device: str, crop: float, n: int = 100) -> dict:
    """Temps d'inférence moyen (ms) par clip, en batch=1 et batch=32."""
    if device != "cuda":
        return {}
    frames = int(SR * crop) // HOP + 1
    res, was_training = {}, model.training
    model.eval()
    for bs in (1, 32):
        x = torch.randn(bs, 1, N_MELS, frames, device=device)
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            model(x)
        torch.cuda.synchronize()
        res[f"latency_ms_bs{bs}"] = round((time.time() - t0) / n * 1000, 3)
    if was_training:
        model.train()
    return res


@torch.no_grad()
def evaluate_cached(model, wavs, labels, idx, device, amp, frontend, L, bs=64):
    """Évaluation depuis le cache : tout sur GPU, batchs de bs. RMS normalisé."""
    model.eval()
    probs = []
    for b in batches(idx, bs, shuffle=False):
        w = wavs[b].to(device, non_blocking=True).float()
        w = rms_normalize(center_crop(w, L))
        spec = frontend(w, train=False).to(memory_format=torch.channels_last)
        with amp:
            logits = model(spec).squeeze(1).float()
        probs.append(torch.sigmoid(logits).cpu())
    p = torch.cat(probs).numpy()
    y = labels[idx].numpy()
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    acc = accuracy_score(y, p > 0.5)
    return auc, acc, y, p


def src_group(path: Path):
    n = path.name.lower()
    if n.startswith("yt_ai"):
        return "YouTube (Suno v4+/Udio récents)"
    if n.startswith("sonics"):
        return "Suno/Udio (SONICS)"
    if n.startswith("fmc"):
        return "FakeMusicCaps (5 modèles)"
    if n.startswith("ai_"):
        return "MusicGen local"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="dossier contenant human/ et ai/")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--model", default="resnet18", choices=MODELS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32, help="baisser à 16 si OOM VRAM")
    ap.add_argument("--crop", type=float, default=8.0, help="durée du crop d'entraînement (s)")
    ap.add_argument("--cache_sec", type=float, default=12.0,
                    help="durée des segments du cache (s) — doit être >= crop")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--mixup", type=float, default=0.2,
                    help="alpha du mixup (0 = désactivé)")
    ap.add_argument("--p_codec", type=float, default=0.5,
                    help="proba de tirer un échantillon du cache codec (0 = désactivé)")
    ap.add_argument("--codec_workers", type=int, default=8,
                    help="workers ffmpeg pour construire le cache codec")
    ap.add_argument("--yt_boost", type=int, default=1,
                    help="suréchantillonnage des fichiers yt_* dans le train "
                         "(ex. 6 : chaque fichier YouTube vu 6x par époque)")
    ap.add_argument("--compile", action="store_true", help="torch.compile")
    args = ap.parse_args()

    if args.cache_sec < args.crop:
        raise SystemExit("[ERREUR] --cache_sec doit être >= --crop")

    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[INFO] GPU : {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} Go)")

    # ---------- Données -> caches fp16 en RAM ----------
    data = Path(args.data)
    items = collect_items(data)
    n_h = sum(1 for _, y in items if y == 0)
    n_a = sum(1 for _, y in items if y == 1)
    print(f"[INFO] Dataset : {n_h} humains / {n_a} IA")
    srcs = {}
    for p, y in items:
        if y == 1:
            g = src_group(p) or "autre"
            srcs[g] = srcs.get(g, 0) + 1
    if srcs:
        print("[INFO] Sources IA : " + ", ".join(f"{g}={n}" for g, n in sorted(srcs.items())))
    if n_h < 100 or n_a < 100:
        raise SystemExit("[ERREUR] Pas assez de données. Lancez les scripts 01 et 02 d'abord.")

    labels = torch.tensor([y for _, y in items], dtype=torch.float32)
    files = [str(p) for p, _ in items]
    cache_path = data / f"_cache_{args.cache_sec:.0f}s_fp16.pt"
    wavs = build_or_load_cache(items, cache_path, args.cache_sec)

    wavs_codec = None
    if args.p_codec > 0:
        codec_cache_path = data / f"_cache_codec_{args.cache_sec:.0f}s_fp16.pt"
        wavs_codec = build_or_load_codec_cache(wavs, files, codec_cache_path,
                                               args.cache_sec, args.codec_workers)

    # pin_memory duplique temporairement le tenseur : on n'épingle que si la
    # RAM le permet largement (sinon risque d'OOM-kill avec 2 caches de ~8 Go)
    total_gb = (wavs.nbytes + (wavs_codec.nbytes if wavs_codec is not None else 0)) / 1e9
    if total_gb < 12:
        try:
            wavs = wavs.pin_memory()  # transferts CPU->GPU plus rapides
            if wavs_codec is not None:
                wavs_codec = wavs_codec.pin_memory()
            print("[INFO] Caches épinglés en RAM (pin_memory)")
        except Exception:
            pass
    else:
        print(f"[INFO] Caches = {total_gb:.1f} Go -> pin_memory désactivé "
              f"(économie de RAM, impact vitesse négligeable)")

    tr, va, te = split_indices(labels)
    print(f"[INFO] Split : train={len(tr)}  val={len(va)}  test={len(te)}")

    # Suréchantillonnage YouTube : yt_ai ET yt_human (symétrie du pipeline),
    # uniquement dans le train — val/test restent intacts.
    if args.yt_boost > 1:
        yt_in_tr = torch.tensor(
            [Path(files[i]).name.lower().startswith(("yt_ai", "yt_human"))
             for i in tr.tolist()], dtype=torch.bool)
        yt_tr = tr[yt_in_tr]
        if len(yt_tr):
            tr = torch.cat([tr] + [yt_tr] * (args.yt_boost - 1))
            print(f"[INFO] Suréchantillonnage YouTube x{args.yt_boost} : "
                  f"{len(yt_tr)} fichiers yt_* -> train effectif={len(tr)}")
        else:
            print("[WARN] --yt_boost demandé mais aucun fichier yt_* dans le train")

    # ---------- Modèle / optim ----------
    model = build_model(args.model).to(device).to(memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model)
    n_params = count_params(model)
    print(f"[INFO] Modèle : {args.model} — {n_params/1e6:.3f} M paramètres")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch)
    loss_fn = nn.BCEWithLogitsLoss()
    LS = 0.05
    amp = (torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
           if device == "cuda" else nullcontext())
    frontend = MelFrontend().to(device)
    labels_gpu = labels.to(device)
    L = int(SR * args.crop)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "train_log.txt", "a", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(str(msg) + "\n")
        log_file.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} | modèle={args.model} | "
        f"train={len(tr)} val={len(va)} test={len(te)} | TOUT-GPU | "
        f"p_codec={args.p_codec} | rms_norm={RMS_TARGET_DB} dBFS ===")

    best_auc, bad_epochs, history = -1.0, 0, []

    # ---------- Boucle d'entraînement : 100 % GPU ----------
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot_loss, seen = time.time(), 0.0, 0
        pbar = tqdm(batches(tr, args.batch, shuffle=True),
                    total=steps_per_epoch, desc=f"Ép. {epoch:02d}/{args.epochs}",
                    dynamic_ncols=True, smoothing=0.1)
        for bi in pbar:
            # Tirage par échantillon : cache original OU cache codec (p_codec)
            if wavs_codec is not None:
                mask = torch.rand(len(bi)) < args.p_codec
                w_cpu = wavs[bi]  # l'indexation avancée copie déjà
                if mask.any():
                    w_cpu[mask] = wavs_codec[bi[mask]]
            else:
                w_cpu = wavs[bi]
            w = w_cpu.to(device, non_blocking=True).float()      # [B, 1, T_cache]
            y = labels_gpu[bi]
            y_s = y * (1 - 2 * LS) + LS

            w = rms_normalize(w)                                 # niveau neutralisé
            w = gpu_augment(w, L)                                # augs sur GPU
            spec = frontend(w, train=True).to(memory_format=torch.channels_last)

            if args.mixup > 0 and random.random() < 0.5:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(spec.size(0), device=device)
                spec = lam * spec + (1 - lam) * spec[perm]
                y_s = lam * y_s + (1 - lam) * y_s[perm]

            with amp:
                loss = loss_fn(model(spec).squeeze(1), y_s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(bi)
            seen += len(bi)
            pbar.set_postfix(loss=f"{tot_loss/seen:.4f}")

        # Sélection sur la moyenne AUC(val original) + AUC(val codec) -> robustesse
        auc_o, acc_o, _, _ = evaluate_cached(model, wavs, labels, va, device, amp, frontend, L)
        if wavs_codec is not None:
            auc_c, acc_c, _, _ = evaluate_cached(model, wavs_codec, labels, va,
                                                 device, amp, frontend, L)
            auc_sel = (auc_o + auc_c) / 2
            log(f"[Ép. {epoch:02d}] loss={tot_loss/max(seen,1):.4f}  "
                f"val_AUC={auc_o:.4f} (codec={auc_c:.4f}, sél={auc_sel:.4f})  "
                f"val_acc={acc_o:.4f}/{acc_c:.4f}  ({time.time()-t0:.0f}s)")
        else:
            auc_c, auc_sel = float("nan"), auc_o
            log(f"[Ép. {epoch:02d}] loss={tot_loss/max(seen,1):.4f}  "
                f"val_AUC={auc_o:.4f}  val_acc={acc_o:.4f}  ({time.time()-t0:.0f}s)")
        history.append({"epoch": epoch, "loss": tot_loss / max(seen, 1),
                        "val_auc": auc_o, "val_auc_codec": auc_c, "val_auc_sel": auc_sel})

        if auc_sel > best_auc:
            best_auc, bad_epochs = auc_sel, 0
            torch.save({"model": model.state_dict(), "arch": args.model,
                        "crop": args.crop, "sr": SR, "rms_norm": True,
                        "rms_target_db": RMS_TARGET_DB}, out / "best_model.pt")
            log(f"           -> nouveau meilleur modèle sauvegardé (AUC sél={auc_sel:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                log(f"[INFO] Early stopping (patience={args.patience})")
                break

    # ---------- Test final : original ET version codec (robustesse) ----------
    ckpt = torch.load(out / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    auc, acc, y, p = evaluate_cached(model, wavs, labels, te, device, amp, frontend, L)
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i_eer = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i_eer] + fnr[i_eer]) / 2)
    cm = confusion_matrix(y, p > 0.5)
    latency = bench_latency(model, device, args.crop)

    log("\n===== RÉSULTATS TEST (global) =====")
    log(f"Modèle = {args.model} ({n_params/1e6:.3f} M params)")
    log(f"AUC = {auc:.4f} | Accuracy = {acc:.4f} | EER = {eer:.4f}")
    test_codec = {}
    if wavs_codec is not None:
        auc_tc, acc_tc, y_tc, p_tc = evaluate_cached(model, wavs_codec, labels, te,
                                                     device, amp, frontend, L)
        cm_tc = confusion_matrix(y_tc, p_tc > 0.5)
        test_codec = {"auc": auc_tc, "acc": acc_tc, "cm": cm_tc.tolist()}
        log(f"ROBUSTESSE (test ré-encodé loudnorm+codec, pipeline YouTube-like) : "
            f"AUC = {auc_tc:.4f} | Accuracy = {acc_tc:.4f}")
        log(f"  -> si cet AUC est proche de l'AUC original, le biais de codec est corrigé.")
    if latency:
        log(f"Latence : {latency.get('latency_ms_bs1')} ms/clip (bs=1), "
            f"{latency.get('latency_ms_bs32')} ms/clip (bs=32)")
    log(f"Matrice de confusion [[humain->humain, humain->IA], [IA->humain, IA->IA]] :\n{cm}")

    # ---------- Détection PAR SOURCE IA ----------
    log("\n===== DÉTECTION PAR SOURCE IA (test) =====")
    y_arr, p_arr = np.asarray(y), np.asarray(p)
    human_idx = np.where(y_arr == 0)[0]
    per_src = {}
    groups = sorted({g for i in te.tolist() if (g := src_group(items[i][0]))})
    for g in groups:
        gi = np.array([k for k, i in enumerate(te.tolist()) if src_group(items[i][0]) == g])
        sel = np.concatenate([gi, human_idx])
        g_auc = float(roc_auc_score(y_arr[sel], p_arr[sel]))
        g_det = float((p_arr[gi] > 0.5).mean())
        per_src[g] = {"auc_vs_humains": g_auc, "taux_detection": g_det, "n": int(len(gi))}
        log(f"  {g:32s} AUC={g_auc:.4f}  détectées IA = {g_det*100:5.1f} %  (n={len(gi)})")
    if not per_src:
        log("  (sources non identifiables : nommez les fichiers ai_*, sonics_*, fmc_* ou yt_ai_*)")
    log("  -> Si une source est faible (<90 %), ajoutez-en davantage au dataset.")

    json.dump({"model": args.model, "params": n_params, "latency": latency,
               "test_auc": auc, "test_acc": acc, "test_eer": eer,
               "test_codec": test_codec,
               "cm": cm.tolist(), "per_source": per_src, "history": history},
              open(out / "metrics.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr)
    axes[0].set_title(f"ROC (AUC={auc:.3f})")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1], ["humain", "IA"])
    axes[1].set_yticks([0, 1], ["humain", "IA"])
    axes[1].set_title("Matrice de confusion")
    for (i, j), v in np.ndenumerate(cm):
        axes[1].text(j, i, str(v), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out / "test_curves.png", dpi=150)

    print(f"\n[OK] Modèle : {out/'best_model.pt'}")
    print(f"[OK] Métriques + graphiques : {out}/")
    print(f"[OK] Log complet : {out/'train_log.txt'}")
    log_file.close()


if __name__ == "__main__":
    main()

