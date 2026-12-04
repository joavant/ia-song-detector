#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04 - PRÉDICTION : une chanson est-elle générée par IA ?

Découpe la chanson en fenêtres glissantes (crop de 8 s, pas de 4 s),
applique la MÊME normalisation RMS qu'à l'entraînement (si le checkpoint
l'indique), moyenne les probabilités, et affiche le verdict.

Exemples :
    python 04_predict.py ma_chanson.mp3
    python 04_predict.py ma_chanson.wav --model runs/tinycnn_v2/best_model.pt
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import torch
import torchaudio

from importlib import util as _ilu
_spec = _ilu.spec_from_file_location("train_mod", Path(__file__).parent / "03_train.py")
_tmod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_tmod)  # réutilise build_model, rms_normalize, constantes


def load_audio(path: Path, sr: int) -> torch.Tensor:
    try:
        wav, s = torchaudio.load(str(path))
    except Exception:
        # Fallback ffmpeg pour les formats exotiques (m4a, ogg, webm...)
        tmp = Path(tempfile.gettempdir()) / "predict_tmp.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path),
                        "-ac", "1", "-ar", str(sr), str(tmp)], check=True)
        wav, s = torchaudio.load(str(tmp))
    wav = wav.mean(0, keepdim=True)
    if s != sr:
        wav = torchaudio.functional.resample(wav, s, sr)
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song", help="fichier audio à analyser")
    ap.add_argument("--model", default="runs/tinycnn_v2/best_model.pt")
    ap.add_argument("--hop", type=float, default=4.0, help="pas des fenêtres (s)")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    crop, sr = ckpt.get("crop", 8.0), ckpt.get("sr", _tmod.SR)
    use_rms = ckpt.get("rms_norm", False)
    model = _tmod.build_model(ckpt.get("arch", "resnet18")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=_tmod.N_FFT, hop_length=_tmod.HOP, n_mels=_tmod.N_MELS,
        f_min=_tmod.F_MIN, f_max=_tmod.F_MAX, power=2.0)
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    wav = load_audio(Path(args.song), sr)
    L, H = int(sr * crop), int(sr * args.hop)
    if wav.shape[1] < L:
        wav = torch.nn.functional.pad(wav, (0, L - wav.shape[1]))
    windows = [wav[:, s:s + L] for s in range(0, wav.shape[1] - L + 1, H)] or [wav[:, :L]]

    probs = []
    with torch.no_grad():
        for i in range(0, len(windows), 32):
            specs = []
            for w in windows[i:i + 32]:
                if use_rms:
                    w = _tmod.rms_normalize(w)
                s = to_db(mel(w))
                specs.append((s - s.mean()) / (s.std() + 1e-6))
            x = torch.stack(specs).to(device)
            probs.extend(torch.sigmoid(model(x).squeeze(1).float()).cpu().tolist())

    p = sum(probs) / len(probs)
    verdict = "IA" if p > args.threshold else "HUMAIN"
    print(f"\nFichier    : {args.song}")
    print(f"Fenêtres   : {len(probs)} (crop {crop:.0f} s, pas {args.hop:.0f} s)")
    print(f"p(IA)      : {p:.3f}  (min {min(probs):.3f} / max {max(probs):.3f})")
    print(f"VERDICT    : {verdict}  (seuil {args.threshold})")


if __name__ == "__main__":
    main()

