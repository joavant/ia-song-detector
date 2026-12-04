#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05 - VÉRIFICATION du dataset : garantit qu'il ne contient QUE des fichiers audio
(MP3 / WAV) lisibles — aucun MIDI (.mid/.midi) ni aucun autre format symbolique.

Pour chaque fichier :
  1. L'extension doit être .wav ou .mp3
  2. La signature binaire est contrôlée :
       - WAV : en-tête "RIFF....WAVE"
       - MP3 : en-tête "ID3" ou sync MPEG (0xFF Ex)
  3. torchaudio tente de lire les métadonnées (sample rate, durée)

Exemple :
    python 05_verify_dataset.py --data dataset            # rapport seul
    python 05_verify_dataset.py --data dataset --purge    # + quarantaine des invalides
"""
import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

AUDIO_EXT = {".wav", ".mp3"}
BANNED_EXT = {".mid", ".midi", ".kar", ".rmi", ".mus", ".mxl", ".musicxml",
              ".abc", ".ly", ".gp5", ".ptb"}


def magic_ok(path: Path) -> bool:
    """Vérifie la signature binaire du fichier (vrai audio, pas un fichier renommé)."""
    try:
        head = path.open("rb").read(12)
    except OSError:
        return False
    if len(head) < 4:
        return False
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":      # WAV
        return True
    if head[:3] == b"ID3":                                   # MP3 avec tags ID3v2
        return True
    if head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:         # MP3 frame sync
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--purge", action="store_true",
                    help="déplace les fichiers invalides vers dataset/_quarantaine/")
    args = ap.parse_args()

    root = Path(args.data)
    if not root.exists():
        sys.exit(f"[ERREUR] Dossier introuvable : {root}")

    quarantine = root / "_quarantaine"
    total_ok, problems = 0, []

    for sub in ("human", "ai"):
        folder = root / sub
        if not folder.exists():
            print(f"[WARN] Dossier absent : {folder}")
            continue

        files = [p for p in folder.rglob("*") if p.is_file()]
        srs, durations = Counter(), 0.0
        n_ok = 0

        for p in files:
            ext = p.suffix.lower()
            # 1) Extension
            if ext in BANNED_EXT or ext not in AUDIO_EXT:
                problems.append((p, f"extension interdite/non-audio ({ext})"))
                continue
            # 2) Signature binaire
            if not magic_ok(p):
                problems.append((p, "signature binaire invalide (pas du vrai wav/mp3)"))
                continue
            # 3) Métadonnées lisibles
            try:
                import torchaudio
                info = torchaudio.info(str(p))
                srs[f"{info.sample_rate} Hz"] += 1
                durations += info.num_frames / info.sample_rate
            except Exception as e:
                problems.append((p, f"illisible : {e}"))
                continue
            n_ok += 1

        total_ok += n_ok
        h = durations / 3600
        print(f"\n== {sub}/ ==  {n_ok}/{len(files)} fichiers audio valides "
              f"({h:.2f} h de son)")
        if srs:
            print("   Sample rates : " + ", ".join(f"{k} × {v}" for k, v in srs.most_common()))

    print("\n" + "=" * 60)
    if problems:
        print(f"[WARN] {len(problems)} fichier(s) NON conformes :")
        for p, why in problems[:50]:
            print(f"   - {p} : {why}")
        if len(problems) > 50:
            print(f"   ... et {len(problems) - 50} autres")
        if args.purge:
            for p, _ in problems:
                dst = quarantine / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dst))
            print(f"\n[OK] Fichiers déplacés vers {quarantine}/")
        else:
            print("\nRelancez avec --purge pour les mettre en quarantaine.")
    else:
        print(f"{total_ok} fichiers : 100 % audio (WAV/MP3), aucun MIDI ni format symbolique.")

    print("=" * 60)


if __name__ == "__main__":
    main()
