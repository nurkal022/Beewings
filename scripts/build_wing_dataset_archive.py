# -*- coding: utf-8 -*-
"""Collect every *labeled* wing image from the raw folders into one archive,
with byte-identical duplicates removed.

A labeled image is a jpg/png that has landmarks either
  * in a sibling ``<stem>.dw.png`` (IdentiFly/DrawWing, landmarks in PNG text), or
  * in a ``.tps`` file in the same folder (IMAGE=<name>, LM=N with N > 0).

Images are deduplicated by SHA-1 of their bytes; each unique image gets an id
``w_<sha1[:12]>``. Landmark records are deduplicated per (image, N, coords).

Output (zip):
  images/<id>.<ext>          original image bytes
  dw/<id>.dw.png             IdentiFly file (if any)
  landmarks_<N>.tps          all N-point records, IMAGE=<id>.<ext>
  manifest.csv               id -> source paths, which labels exist
  conflicts.csv              same image + N, different coordinates (first kept)

Run:  python3 scripts/build_wing_dataset_archive.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

SOURCES = ["realData", "ОтТимураТочки", "скан", "проба"]  # data/ is a copy of realData
IMG_EXT = {".jpg", ".jpeg", ".png"}
SKIP_DIR = re.compile(r"trash|мусор", re.I)


def sha1(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_plain_image(p: Path) -> bool:
    n = p.name.lower()
    return (p.suffix.lower() in IMG_EXT and not n.endswith(".dw.png")
            and not n.endswith("_cva.png"))


def read_text(p: Path) -> str:
    raw = p.read_bytes()
    for enc in ("utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def parse_tps(p: Path):
    """Yield (image_basename, n, coords_tuple, extra_lines)."""
    rec = None
    out = []

    def flush():
        if rec and rec["n"] >= 3 and rec["image"] and len(rec["pts"]) == rec["n"]:
            out.append(rec)

    for line in read_text(p).splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"LM\s*=\s*(\d+)", s, re.I)
        if m:
            flush()
            rec = {"n": int(m.group(1)), "pts": [], "image": None, "extra": []}
            continue
        if rec is None:
            continue
        if s.upper().startswith("IMAGE="):
            rec["image"] = re.split(r"[\\/]", s[6:].strip())[-1]
        elif s.upper().startswith(("ID=", "SCALE=", "COMMENT=")):
            if not s.upper().startswith("ID="):
                rec["extra"].append(s)
        elif len(rec["pts"]) < rec["n"]:
            try:
                x, y = (float(v) for v in s.split()[:2])
                rec["pts"].append((x, y))
            except ValueError:
                pass
    flush()
    return out


def dw_landmarks(p: Path):
    try:
        txt = Image.open(p).info.get("IdentiFly", "")
    except Exception:
        return None
    m = re.search(r"landmarks:([\d\s.\-]+)", txt)
    if not m:
        return None
    v = m.group(1).split()
    return v if len(v) >= 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="wings_labeled_dataset.zip")
    args = ap.parse_args()
    root = Path(args.root)

    img_hash = {}                     # path -> sha1
    images = {}                       # sha1 -> first path
    sources = defaultdict(list)       # sha1 -> all paths
    dw_for = {}                       # sha1 -> dw.png path
    dw_extra = 0
    lm = {}                           # (sha1, n) -> (pts, extra, tps path)
    conflicts = []
    seen_dw = set()

    def add_image(p: Path) -> str:
        if p not in img_hash:
            h = sha1(p)
            img_hash[p] = h
            images.setdefault(h, p)
            sources[h].append(p)
        return img_hash[p]

    dirs = []
    for s in SOURCES:
        for d in sorted((root / s).rglob("*")):
            if d.is_dir() and not SKIP_DIR.search(str(d.relative_to(root))):
                dirs.append(d)
        dirs.append(root / s)

    for d in dirs:
        files = [f for f in d.iterdir() if f.is_file()]
        by_name = {f.name.lower(): f for f in files if is_plain_image(f)}
        by_stem = {f.stem.lower(): f for f in by_name.values()}

        # 1) IdentiFly .dw.png
        for f in files:
            if not f.name.lower().endswith(".dw.png") or dw_landmarks(f) is None:
                continue
            dh = sha1(f)
            if dh in seen_dw:
                continue
            seen_dw.add(dh)
            stem = f.name[:-len(".dw.png")].lower()
            img = by_stem.get(stem)
            h = add_image(img) if img else add_image(f)  # dw.png alone is the image
            if h in dw_for:
                dw_extra += 1
            else:
                dw_for[h] = f

        # 2) TPS
        tps_files = sorted((f for f in files if f.suffix.lower() == ".tps"),
                           key=lambda f: bool(re.search(r"old|копия", f.name, re.I)))
        for t in tps_files:
            for r in parse_tps(t):
                img = by_name.get(r["image"].lower())
                if img is None:
                    continue
                h = add_image(img)
                key = (h, r["n"])
                pts = tuple(r["pts"])
                if key not in lm:
                    lm[key] = (pts, r["extra"], t)
                elif lm[key][0] != pts:
                    conflicts.append((f"w_{h[:12]}", r["n"], str(lm[key][2]), str(t)))

    labeled = set(dw_for) | {h for h, _ in lm}
    ext = {h: (".dw.png" if images[h].name.lower().endswith(".dw.png")
               else images[h].suffix.lower().replace(".jpeg", ".jpg")) for h in labeled}
    name = {h: f"w_{h[:12]}{ext[h]}" for h in labeled}

    out = Path(args.out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for h in sorted(labeled):
            if images[h].name.lower().endswith(".dw.png"):
                continue  # only exists as dw/
            z.write(images[h], f"images/{name[h]}")
        for h, p in sorted(dw_for.items()):
            z.write(p, f"dw/w_{h[:12]}.dw.png")

        by_n = defaultdict(list)
        for (h, n), (pts, extra, _) in sorted(lm.items()):
            by_n[n].append((h, pts, extra))
        for n, recs in sorted(by_n.items()):
            buf = io.StringIO()
            for i, (h, pts, extra) in enumerate(recs, 1):
                buf.write(f"LM={n}\n")
                for x, y in pts:
                    buf.write(f"{x:.5f} {y:.5f}\n")
                img_ref = name[h] if not name[h].endswith(".dw.png") else f"w_{h[:12]}.dw.png"
                buf.write(f"IMAGE={img_ref}\nID={i}\n")
                for e in extra:
                    buf.write(e + "\n")
            z.writestr(f"landmarks_{n}.tps", buf.getvalue(), zipfile.ZIP_DEFLATED)

        ns = sorted(by_n)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "file", "has_dw"] + [f"lm{n}" for n in ns] + ["source_paths"])
        for h in sorted(labeled):
            w.writerow([f"w_{h[:12]}", name[h], int(h in dw_for)]
                       + [int((h, n) in lm) for n in ns]
                       + [" | ".join(str(p.relative_to(root)) for p in sources[h])])
        z.writestr("manifest.csv", buf.getvalue(), zipfile.ZIP_DEFLATED)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "n", "kept_from", "dropped_from"])
        w.writerows(conflicts)
        z.writestr("conflicts.csv", buf.getvalue(), zipfile.ZIP_DEFLATED)

    print(f"labeled unique images: {len(labeled)}")
    print(f"  with dw.png: {len(dw_for)}  (extra distinct dw for same image skipped: {dw_extra})")
    for n in ns:
        print(f"  lm{n}: {sum(1 for h, k in lm if k == n)}")
    print(f"coordinate conflicts: {len(conflicts)}")
    print(f"-> {out}  {out.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
