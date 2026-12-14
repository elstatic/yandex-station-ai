"""Build an owner voice profile (`owner.npy` + `owner.json`) from recorded WAV samples.

Usage:
    python -m src.speaker.enroll --dir ./data/speaker/samples --out ./data/speaker --dry-run
    python -m src.speaker.enroll --dir ./data/speaker/samples --out ./data/speaker
    python -m src.speaker.enroll --exclude bad1.wav --exclude-list exclude.txt

The largest agglomerative cosine cluster is treated as the owner; any remaining clusters
(other household members, TV, radio) are treated as impostors to calibrate the threshold.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from . import speaker as S


def eer(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    best = (2.0, 0.5, 0.5)
    for t in np.unique(np.concatenate([pos, neg])):
        fr = float((pos < t).mean())
        fa = float((neg >= t).mean())
        if abs(fr - fa) < best[0]:
            best = (abs(fr - fa), (fr + fa) / 2.0, float(t))
    return best[1], best[2]


def main():
    default_dir = os.environ.get("SPEAKER_SAMPLES_DIR", os.path.join(S.DEFAULT_DATA_DIR, "samples"))
    default_out = os.environ.get("SPEAKER_PROFILE_DIR", S.DEFAULT_DATA_DIR)

    ap = argparse.ArgumentParser(description="Build owner voice profile from WAV samples")
    ap.add_argument("--dir", default=default_dir, help="Directory with recorded .wav (and optional .txt) files")
    ap.add_argument("--exclude", action="append", default=[], help="Filename to exclude (repeatable)")
    ap.add_argument("--exclude-list", help="Text file with filenames/paths to exclude")
    ap.add_argument("--distance", type=float, default=0.55, help="Cosine distance threshold for clustering")
    ap.add_argument("--min-sec", type=float, default=1.0, help="Ignore utterances shorter than this (seconds)")
    ap.add_argument("--margin", type=float, default=0.03, help="Safety margin biased toward accepting the owner")
    ap.add_argument("--out", default=default_out, help="Output directory for owner.npy and owner.json")
    ap.add_argument("--dry-run", action="store_true", help="Inspect clusters without writing profile files")
    ap.add_argument(
        "--single-track",
        action="store_true",
        help="Do not split standard mic and secondary (-web) samples into separate centroids",
    )
    a = ap.parse_args()

    excl = {os.path.basename(x) for x in a.exclude}
    if a.exclude_list:
        with open(a.exclude_list, encoding="utf-8") as f:
            excl |= {os.path.basename(line.strip()) for line in f if line.strip()}

    files, embs, texts, durs = [], [], [], []
    t0 = time.time()
    for f in sorted(glob.glob(os.path.join(a.dir, "*.wav"))):
        if os.path.basename(f) in excl:
            continue
        w = S.load_wav16k(f)
        d = len(w) / S.SR
        if d < a.min_sec:
            continue
        txt_path = f[:-4] + ".txt"
        txt = open(txt_path, encoding="utf-8").read().strip() if os.path.exists(txt_path) else ""
        files.append(f)
        embs.append(S.embed(w))
        texts.append(txt)
        durs.append(d)

    if len(files) < 3:
        sys.exit(f"Слишком мало фраз длиннее {a.min_sec} с: {len(files)} (желательно 10–20+)")

    E = np.stack(embs)
    print(f"Фраз: {len(files)} (исключено вручную: {len(excl)}), эмбеддинги за {time.time() - t0:.1f} с")

    lab = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=a.distance,
    ).fit_predict(E)
    order = sorted(set(lab), key=lambda c: -(lab == c).sum())
    owner_c = order[0]

    web = np.array([os.path.basename(f)[:-4].endswith("-web") for f in files])
    owner_cs = {owner_c}
    if not a.single_track and web.any() and (~web).any():
        for track in (web, ~web):
            cs = [c for c in order if (lab[track] == c).sum() >= 3]
            if cs:
                owner_cs.add(max(cs, key=lambda c: (lab[track] == c).sum()))

    for rank, c in enumerate(order):
        idx = np.where(lab == c)[0]
        cen = E[idx].mean(0)
        cen /= np.linalg.norm(cen)
        tag = "ХОЗЯИН" if c in owner_cs else ("одиночка/выброс" if len(idx) == 1 else "чужой голос")
        print(f"\n== Кластер {rank}: {len(idx)} фраз, {sum(durs[i] for i in idx):.0f} с — {tag}")
        for i in idx[np.argsort(E[idx] @ cen)][:6]:
            print(f"   {E[i] @ cen:.2f}  {files[i]}  «{texts[i][:70]}»")
        if len(idx) > 6:
            print(f"   … ещё {len(idx) - 6}")

    oth = np.where(~np.isin(lab, list(owner_cs)))[0]
    cents, keep_all, loo_all = [], [], []
    for c in sorted(owner_cs, key=lambda c: -(lab == c).sum()):
        own = np.where(lab == c)[0]
        cen = E[own].mean(0)
        cen /= np.linalg.norm(cen)
        sc = E[own] @ cen
        keep = own[sc >= np.median(sc) - 3 * max(1e-3, np.std(sc))]
        pc = E[keep].mean(0)
        cents.append(pc / np.linalg.norm(pc))
        tot = E[keep].sum(0)
        loo_all += [
            float(np.dot(E[i], (tot - E[i]) / np.linalg.norm(tot - E[i]))) if len(keep) > 1 else 1.0
            for i in keep
        ]
        keep_all += list(keep)

    prof = np.stack(cents) if len(cents) > 1 else cents[0]
    keep = np.array(keep_all)
    loo = np.array(loo_all)
    if len(cents) > 1:
        print(f"\nПрофиль из {len(cents)} центроидов (основной микрофон + дополнительный канал)")

    neg = (E[oth] @ np.atleast_2d(prof).T).max(1) if len(oth) else np.array([])
    if len(neg):
        e, t_eer = eer(loo, neg)
        lo, hi = float(neg.max()), float(np.percentile(loo, 3))
        thr = min((lo + hi) / 2.0, hi - a.margin) if lo < hi else t_eer - a.margin
    else:
        e, t_eer = None, None
        thr = min(S.DEFAULT_THRESHOLD, float(np.percentile(loo, 3)) - a.margin)
    thr = max(thr, 0.25)

    fr = float((loo < thr).mean())
    fa = float((neg >= thr).mean()) if len(neg) else float("nan")
    print(f"\nПрофиль из {len(keep)} фраз; баллы хозяина: мин {loo.min():.2f}, медиана {np.median(loo):.2f}")
    if len(neg):
        print(f"Чужие: макс {neg.max():.2f}, медиана {np.median(neg):.2f}; EER {e * 100:.1f}% при {t_eer:.2f}")
        print(f"ПОРОГ {thr:.2f}: ложный отказ {fr * 100:.1f}%, ложный допуск {fa * 100:.1f}%")
    else:
        print(f"ПОРОГ {thr:.2f} (чужих голосов в выборке нет — порог ориентировочный)")

    if a.dry_run:
        print("(dry-run: профиль не записан)")
        return

    os.makedirs(a.out, mode=0o700, exist_ok=True)
    np.save(os.path.join(a.out, "owner.npy"), prof)
    with open(os.path.join(a.out, "owner.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": round(thr, 3),
                "model": os.path.basename(os.environ.get("SPEAKER_MODEL", S.MODEL)),
                "n_files": int(len(keep)),
                "eer": e,
                "false_reject": fr,
                "false_accept": None if not len(neg) else fa,
                "built": time.strftime("%Y-%m-%d %H:%M"),
                "files": [os.path.basename(files[i]) for i in keep],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Записано: {os.path.join(a.out, 'owner.npy')}, {os.path.join(a.out, 'owner.json')}")


if __name__ == "__main__":
    main()
