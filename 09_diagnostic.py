#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09 - Diagnostic : le modele depend-il du codec ?

Mode 1 (dataset) : score des humains/IA du dataset, en original puis apres
                   passage par un mp3 (test du biais de codec).
Mode 2 (dossier) : score de chaque fichier d'un dossier (ex. chansons YouTube).

Applique la MEME normalisation RMS qu'a l'entrainement si le checkpoint
l'indique (champ "rms_norm" sauvegarde par le 03_train.py version robuste).

Exemples :
    python 09_diagnostic.py --model runs/tinycnn_v2/best_model.pt --data dataset --n 40
    python 09_diagnostic.py --model runs/tinycnn_v2/best_model.pt --folder youtube_eval/ia
"""
import argparse
import random
import subprocess
import tempfile
from importlib import util as _ilu
from pathlib import Path

import torch
import torchaudio

_spec = _ilu.spec_from_file_location("train_mod", Path(__file__).parent / "03_train.py")
tmod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(tmod)

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".webm"}


def load_wav(src, sr, tmp, bitrate=None):
    """Charge en mono sr Hz. Si bitrate : passe d'abord par un mp3 de ce debit."""
    cur = Path(src)
    if bitrate:
        mp3 = tmp / "reenc.mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cur), "-ac", "1",
                        "-ar", "44100", "-b:a", bitrate, str(mp3)], check=True)
        cur = mp3
    wav_path = tmp / "reenc.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cur), "-ac", "1",
                    "-ar", str(sr), str(wav_path)], check=True)
    wav, _ = torchaudio.load(str(wav_path))
    return wav


def score(wav, model, mel, to_db, sr, crop, hop, device, use_rms):
    L, H = int(sr * crop), int(sr * hop)
    if wav.shape[1] < L:
        wav = torch.nn.functional.pad(wav, (0, L - wav.shape[1]))
    windows = [wav[:, s:s + L] for s in range(0, wav.shape[1] - L + 1, H)] or [wav[:, :L]]
    probs = []
    with torch.no_grad():
        for i in range(0, len(windows), 32):
            specs = []
            for w in windows[i:i + 32]:
                if use_rms:
                    w = tmod.rms_normalize(w)
                s = to_db(mel(w))
                specs.append((s - s.mean()) / (s.std() + 1e-6))
            x = torch.stack(specs).to(device)
            probs.extend(torch.sigmoid(model(x).squeeze(1).float()).cpu().tolist())
    return sum(probs) / len(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/tinycnn_v2/best_model.pt")
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--folder", default=None, help="dossier de chansons a scorer")
    ap.add_argument("--n", type=int, default=40, help="fichiers par classe (mode dataset)")
    ap.add_argument("--bitrate", default="128k")
    ap.add_argument("--hop", type=float, default=4.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    crop, sr = ckpt.get("crop", 8.0), ckpt.get("sr", 32000)
    use_rms = ckpt.get("rms_norm", False)
    model = tmod.build_model(ckpt.get("arch", "resnet18")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=tmod.N_FFT, hop_length=tmod.HOP, n_mels=tmod.N_MELS,
        f_min=tmod.F_MIN, f_max=tmod.F_MAX, power=2.0)
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power")

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)

        if args.folder:
            files = sorted(p for p in Path(args.folder).rglob("*")
                           if p.suffix.lower() in AUDIO_EXT)
            print(f"{'fichier':50s} {'p_IA':>6s}  verdict")
            n_ia = 0
            for p in files:
                pr = score(load_wav(p, sr, tmp), model, mel, to_db, sr, crop,
                           args.hop, device, use_rms)
                n_ia += pr > args.threshold
                print(f"{p.name[:50]:50s} {pr:6.3f}  "
                      f"{'IA' if pr > args.threshold else 'HUMAIN'}")
            print(f"\n{n_ia}/{len(files)} classes IA (seuil {args.threshold})")
            return

        rng = random.Random(0)
        for label, sub in ((0, "human"), (1, "ai")):
            files = [p for p in (Path(args.data) / sub).glob("*.wav")]
            files = rng.sample(files, min(args.n, len(files)))
            for tag, br in (("original", None), (f"mp3 {args.bitrate}", args.bitrate)):
                ps = [score(load_wav(p, sr, tmp, br), model, mel, to_db, sr, crop,
                            args.hop, device, use_rms) for p in files]
                mean_p = sum(ps) / len(ps)
                acc = sum((p > args.threshold) == bool(label) for p in ps) / len(ps)
                print(f"{sub:6s} {tag:12s} p_IA moyen={mean_p:.3f}  "
                      f"accuracy={acc*100:5.1f} %  (n={len(ps)})")


if __name__ == "__main__":
    main()

