#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07 - DISTILLATION DE CONNAISSANCES (version TOUT-GPU + ROBUSTESSE CODEC)

L'enseignant (ex. ResNet18, 11 M params) guide l'étudiant (ex. TinyCNN, ~0.12 M)
via ses probabilités "douces" (dark knowledge, Hinton et al.). Résultat typique :
l'étudiant récupère ~98-99 % de l'AUC du teacher avec 50-100x moins de paramètres.

Utilise les MÊMES caches GPU que 03_train.py (original + codec loudnorm/mp3/aac/opus,
réutilisés automatiquement -> démarrage immédiat si le teacher vient d'être entraîné),
la MÊME normalisation RMS, et le même split (seed 42) -> comparaison honnête.
L'étudiant hérite donc de la robustesse du teacher (p_codec, RMS) et son checkpoint
porte le flag rms_norm -> 04_predict.py / 09_diagnostic.py restent cohérents.

Exemples :
    python 07_distill.py --teacher runs/teacher2/best_model.pt --student tinycnn --epochs 150
    python 07_distill.py --teacher runs/teacher2/best_model.pt --student mobilenetv3_small
"""
import argparse
import json
import time
from contextlib import nullcontext
from importlib import util as _ilu
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

# Réutilise tout le pipeline TOUT-GPU de 03_train.py
_spec = _ilu.spec_from_file_location("train_mod", Path(__file__).parent / "03_train.py")
tmod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(tmod)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="runs/teacher/best_model.pt")
    ap.add_argument("--student", default="tinycnn", choices=tmod.MODELS)
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="runs/distill")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=float, default=8.0)
    ap.add_argument("--cache_sec", type=float, default=12.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temperature", type=float, default=4.0, help="T de la distillation")
    ap.add_argument("--alpha", type=float, default=0.7,
                    help="poids de la loss KD (1 = 100 %% imitation du teacher)")
    ap.add_argument("--p_codec", type=float, default=0.5,
                    help="proba de tirer un échantillon du cache codec (0 = désactivé)")
    ap.add_argument("--codec_workers", type=int, default=8)
    ap.add_argument("--yt_boost", type=int, default=1,
                    help="suréchantillonnage des fichiers yt_* dans le train (comme 03)")
    ap.add_argument("--patience", type=int, default=6)
    args = ap.parse_args()

    tmod.set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ---------- Teacher (gelé) ----------
    ckpt = torch.load(args.teacher, map_location=device, weights_only=False)
    teacher_arch = ckpt.get("arch", "resnet18")
    teacher = tmod.build_model(teacher_arch).to(device)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    print(f"[INFO] Teacher : {teacher_arch} ({tmod.count_params(teacher)/1e6:.2f} M params)")

    # ---------- Données : mêmes caches + même split que 03_train.py ----------
    data = Path(args.data)
    items = tmod.collect_items(data)
    labels = torch.tensor([y for _, y in items], dtype=torch.float32)
    files = [str(p) for p, _ in items]
    cache_path = data / f"_cache_{args.cache_sec:.0f}s_fp16.pt"
    wavs = tmod.build_or_load_cache(items, cache_path, args.cache_sec)

    wavs_codec = None
    if args.p_codec > 0:
        codec_cache_path = data / f"_cache_codec_{args.cache_sec:.0f}s_fp16.pt"
        wavs_codec = tmod.build_or_load_codec_cache(wavs, files, codec_cache_path,
                                                    args.cache_sec, args.codec_workers)

    # pin_memory duplique temporairement : on n'épingle que si la RAM le permet
    total_gb = (wavs.nbytes + (wavs_codec.nbytes if wavs_codec is not None else 0)) / 1e9
    if total_gb < 12:
        try:
            wavs = wavs.pin_memory()
            if wavs_codec is not None:
                wavs_codec = wavs_codec.pin_memory()
        except Exception:
            pass
    else:
        print(f"[INFO] Caches = {total_gb:.1f} Go -> pin_memory désactivé")

    tr, va, te = tmod.split_indices(labels)
    print(f"[INFO] Split : train={len(tr)}  val={len(va)}  test={len(te)}")

    # Suréchantillonnage YouTube (train uniquement), identique à 03_train.py
    if args.yt_boost > 1:
        yt_in_tr = torch.tensor(
            [Path(files[i]).name.lower().startswith(("yt_ai", "yt_human"))
             for i in tr.tolist()], dtype=torch.bool)
        yt_tr = tr[yt_in_tr]
        if len(yt_tr):
            tr = torch.cat([tr] + [yt_tr] * (args.yt_boost - 1))
            print(f"[INFO] Suréchantillonnage YouTube x{args.yt_boost} : "
                  f"{len(yt_tr)} fichiers yt_* -> train effectif={len(tr)}")

    # ---------- Student ----------
    student = tmod.build_model(args.student).to(device).to(memory_format=torch.channels_last)
    n_s = tmod.count_params(student)
    print(f"[INFO] Student : {args.student} ({n_s/1e6:.3f} M params)")

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch)
    bce = nn.BCEWithLogitsLoss()
    T, alpha = args.temperature, args.alpha
    amp = (torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
           if device == "cuda" else nullcontext())
    frontend = tmod.MelFrontend().to(device)
    labels_gpu = labels.to(device)
    L = int(tmod.SR * args.crop)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_auc, bad = -1.0, 0

    # ---------- Boucle de distillation : 100 % GPU ----------
    for epoch in range(1, args.epochs + 1):
        student.train()
        t0, tot, seen = time.time(), 0.0, 0
        pbar = tqdm(tmod.batches(tr, args.batch, shuffle=True), total=steps_per_epoch,
                    desc=f"Distill {epoch:02d}/{args.epochs}", dynamic_ncols=True,
                    smoothing=0.1)
        for bi in pbar:
            # Tirage par échantillon : cache original OU cache codec (p_codec)
            if wavs_codec is not None:
                mask = torch.rand(len(bi)) < args.p_codec
                w_cpu = wavs[bi]  # l'indexation avancée copie déjà
                if mask.any():
                    w_cpu[mask] = wavs_codec[bi[mask]]
            else:
                w_cpu = wavs[bi]
            w = w_cpu.to(device, non_blocking=True).float()
            y_s = labels_gpu[bi] * 0.9 + 0.05  # label smoothing identique à 03_train.py

            w = tmod.rms_normalize(w)          # même normalisation que 03_train.py
            w = tmod.gpu_augment(w, L)
            spec = frontend(w, train=True).to(memory_format=torch.channels_last)

            with torch.no_grad(), amp:
                z_t = teacher(spec).squeeze(1).float()
            with amp:
                z_s = student(spec).squeeze(1)
            z_s = z_s.float()

            # Loss KD (imiter le teacher, température T) + loss dure (vrais labels)
            loss_kd = nn.functional.binary_cross_entropy_with_logits(
                z_s / T, torch.sigmoid(z_t / T)) * (T * T)
            loss_hard = bce(z_s, y_s)
            loss = alpha * loss_kd + (1 - alpha) * loss_hard

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(bi)
            seen += len(bi)
            pbar.set_postfix(loss=f"{tot/seen:.4f}")

        # Sélection sur la moyenne AUC(val original) + AUC(val codec) -> robustesse
        auc_o, acc_o, _, _ = tmod.evaluate_cached(student, wavs, labels, va, device, amp,
                                                  frontend, L)
        if wavs_codec is not None:
            auc_c, acc_c, _, _ = tmod.evaluate_cached(student, wavs_codec, labels, va,
                                                      device, amp, frontend, L)
            auc_sel = (auc_o + auc_c) / 2
            print(f"[Ép. {epoch:02d}] loss={tot/max(seen,1):.4f}  "
                  f"val_AUC={auc_o:.4f} (codec={auc_c:.4f}, sél={auc_sel:.4f})  "
                  f"val_acc={acc_o:.4f}/{acc_c:.4f}  ({time.time()-t0:.0f}s)")
        else:
            auc_sel = auc_o
            print(f"[Ép. {epoch:02d}] loss={tot/max(seen,1):.4f}  val_AUC={auc_o:.4f}  "
                  f"val_acc={acc_o:.4f}  ({time.time()-t0:.0f}s)")
        if auc_sel > best_auc:
            best_auc, bad = auc_sel, 0
            torch.save({"model": student.state_dict(), "arch": args.student,
                        "crop": args.crop, "sr": tmod.SR, "teacher": teacher_arch,
                        "rms_norm": True, "rms_target_db": tmod.RMS_TARGET_DB},
                       out / "best_model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("[INFO] Early stopping")
                break

    # ---------- Comparaison finale teacher vs student (original + codec) ----------
    ck = torch.load(out / "best_model.pt", map_location=device, weights_only=False)
    student.load_state_dict(ck["model"])
    auc_s, acc_s, _, _ = tmod.evaluate_cached(student, wavs, labels, te, device, amp,
                                              frontend, L)
    auc_t, acc_t, _, _ = tmod.evaluate_cached(teacher, wavs, labels, te, device, amp,
                                              frontend, L)
    auc_s_c = auc_t_c = float("nan")
    if wavs_codec is not None:
        auc_s_c, _, _, _ = tmod.evaluate_cached(student, wavs_codec, labels, te, device,
                                                amp, frontend, L)
        auc_t_c, _, _, _ = tmod.evaluate_cached(teacher, wavs_codec, labels, te, device,
                                                amp, frontend, L)
    n_t = tmod.count_params(teacher)
    lat_s = tmod.bench_latency(student, device, args.crop)
    lat_t = tmod.bench_latency(teacher, device, args.crop)

    print("\n===== DISTILLATION : TEACHER vs STUDENT =====")
    print(f"{'modèle':12s}{'params':>10s}{'AUC test':>10s}{'AUC codec':>11s}"
          f"{'acc test':>10s}{'lat. bs=1':>12s}")
    print(f"{teacher_arch:12s}{n_t/1e6:>8.2f}M{auc_t:>10.4f}{auc_t_c:>11.4f}"
          f"{acc_t:>10.4f}{lat_t.get('latency_ms_bs1', float('nan')):>10.2f}ms")
    print(f"{args.student:12s}{n_s/1e6:>8.3f}M{auc_s:>10.4f}{auc_s_c:>11.4f}"
          f"{acc_s:>10.4f}{lat_s.get('latency_ms_bs1', float('nan')):>10.2f}ms")
    print(f"-> compression x{n_t/n_s:.0f} | perte d'AUC : {(auc_t-auc_s)*100:.2f} points")

    json.dump({
        "teacher": {"arch": teacher_arch, "params": n_t, "test_auc": auc_t,
                    "test_auc_codec": auc_t_c, "test_acc": acc_t, "latency": lat_t},
        "student": {"arch": args.student, "params": n_s, "test_auc": auc_s,
                    "test_auc_codec": auc_s_c, "test_acc": acc_s, "latency": lat_s},
        "compression": n_t / n_s,
    }, open(out / "distill_metrics.json", "w"), indent=2)

    print(f"\n[OK] Étudiant : {out/'student_best.pt'}  (compatible avec 04_predict.py)")


if __name__ == "__main__":
    main()

