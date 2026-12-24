"""Download the listed NLST scans from the NCI Imaging Data Commons, keep a small lung box, delete the DICOM files.

python fetch_nlst.py people_nlst.csv DATA

Writes DATA/vol/<person>_0soft.npy, _0sharp.npy (one scan, two reconstructions, same grid) and _1.npy (one year later),
as uint8 at 1.5 mm with HU = value * 6 - 1024, and DATA/info.csv. Open data, no login. About 170 GB pass through in small batches, about 15 GB stay.
"""
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import SimpleITK as sitk
from idc_index import IDCClient
from scipy import ndimage

SPACING, MARGIN, SMALLEST = 1.5, 8, 72
COLUMNS = ["person", "part", "ok", "shape0", "litres0", "hu0", "shape1", "litres1", "hu1", "error"]


def read(folder):
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder)
    if not files:
        raise RuntimeError("no files")
    r = sitk.ImageSeriesReader()
    r.SetFileNames(files)
    return sitk.Cast(sitk.DICOMOrient(r.Execute(), "LPS"), sitk.sitkFloat32)


def lungs(v, spacing):
    """The two largest pockets of air inside the body. None if they hold less than a litre."""
    lab, n = ndimage.label(v > -500)
    if n == 0:
        return None
    s = np.bincount(lab.ravel())
    s[0] = 0
    body = lab == s.argmax()
    filled = np.stack([ndimage.binary_fill_holes(k) for k in body])
    lab, n = ndimage.label(filled & ~body & (v < -400))
    if n == 0:
        return None
    s = np.bincount(lab.ravel())
    s[0] = 0
    m = np.isin(lab, np.argsort(s)[::-1][:2]) & (lab > 0)
    return m if m.sum() * spacing ** 3 > 1.0e6 else None


def lung_box(img):
    """Corners of the lung box in patient space, lung volume in litres and mean lung HU, found at 3 mm."""
    size = [max(1, int(a * b / 3)) for a, b in zip(img.GetSize(), img.GetSpacing())]
    small = sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (3.0,) * 3, img.GetDirection(), -1024.0)
    v = sitk.GetArrayFromImage(small)
    m = lungs(v, 3.0)
    if m is None:
        raise RuntimeError("no lungs found")
    w, o = np.argwhere(m), np.array(img.GetOrigin())
    return o + w.min(0)[::-1] * 3.0, o + (w.max(0) + 1)[::-1] * 3.0, float(m.sum() * 27 / 1e6), float(v[m].mean())


def grid(img, lo, hi):
    o = np.array(img.GetOrigin())
    e = o + np.array(img.GetSize()) * np.array(img.GetSpacing())
    lo, hi = np.maximum(lo - MARGIN * SPACING, o), np.minimum(hi + MARGIN * SPACING, e - np.array(img.GetSpacing()))
    return lo, np.maximum(np.round((hi - lo) / SPACING).astype(int), SMALLEST)


def covers(img, lo, n):
    """Does the image cover at least 95% of the grid along every axis?"""
    o = np.array(img.GetOrigin())
    e, h = o + np.array(img.GetSize()) * np.array(img.GetSpacing()), lo + n * SPACING
    return bool(((np.minimum(e, h) - np.maximum(o, lo)) / (n * SPACING) >= 0.95).all())


def save(img, lo, n, path):
    r = sitk.Resample(img, [int(i) for i in n], sitk.Transform(), sitk.sitkLinear, tuple(map(float, lo)), (SPACING,) * 3,
                      img.GetDirection(), -1024.0)
    np.save(path, np.clip(np.round((sitk.GetArrayFromImage(r) + 1024) / 6), 0, 255).astype(np.uint8))
    return str(tuple(int(i) for i in n[::-1]))


def main():
    people, data = pd.read_csv(sys.argv[1]), sys.argv[2]
    dicom, vol, info, lock, client = f"{data}/dicom", f"{data}/vol", f"{data}/info.csv", threading.Lock(), IDCClient()
    os.makedirs(dicom, exist_ok=True)
    os.makedirs(vol, exist_ok=True)
    if os.path.exists(info):
        people = people[~people.person.isin(pd.read_csv(info).person)]

    def one(r):
        rec, test = dict(person=r.person, part=r.part, ok=1, error=""), r.part.endswith("test")
        try:
            soft = read(f"{dicom}/{r.uid0_soft}")
            lo, hi, litres, hu = lung_box(soft)
            lo, n = grid(soft, lo, hi)
            rec.update(shape0=save(soft, lo, n, f"{vol}/{r.person}_0soft.npy"), litres0=litres, hu0=hu)
            sharp = read(f"{dicom}/{r.uid0_sharp}")
            if not covers(sharp, lo, n):
                if test:
                    raise RuntimeError("the two reconstructions cover different places")
                lo, hi, _, _ = lung_box(sharp)
                lo, n = grid(sharp, lo, hi)
            save(sharp, lo, n, f"{vol}/{r.person}_0sharp.npy")
            if not test:
                later = read(f"{dicom}/{r.uid1}")
                lo, hi, litres, hu = lung_box(later)
                lo, n = grid(later, lo, hi)
                rec.update(shape1=save(later, lo, n, f"{vol}/{r.person}_1.npy"), litres1=litres, hu1=hu)
        except Exception as e:
            rec.update(ok=0, error=repr(e)[:150])
            for k in ("0soft", "0sharp", "1"):
                if os.path.exists(f"{vol}/{r.person}_{k}.npy"):
                    os.remove(f"{vol}/{r.person}_{k}.npy")
        finally:
            for uid in (r.uid0_soft, r.uid0_sharp, r.uid1):
                shutil.rmtree(f"{dicom}/{uid}", ignore_errors=True)
        with lock:
            pd.DataFrame([rec], columns=COLUMNS).to_csv(info, mode="a", header=not os.path.exists(info), index=False)
        return rec["ok"]

    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(people), 10):
            batch = people.iloc[i:i + 10]
            uids = [u for r in batch.itertuples() for u in (r.uid0_soft, r.uid0_sharp) + (() if r.part.endswith("test") else (r.uid1,))]
            client.download_from_selection(downloadDir=dicom, seriesInstanceUID=uids, dirTemplate="%SeriesInstanceUID", quiet=True,
                                           show_progress_bar=False)
            print(f"{i + len(batch)}/{len(people)}, usable in this batch {sum(pool.map(one, list(batch.itertuples())))}", flush=True)


if __name__ == "__main__":
    main()
