"""
Offline accuracy test for the attendance app's face recognizer.

Runs the app's own recognition pipeline on public face datasets, so no
webcam or volunteers are needed:
  Haar face detection (face_model.detect_faces, same settings as the app)
  -> largest face -> 200x200 grayscale crop -> OpenCV LBPH
  -> accept only if LBPH confidence <= threshold (the app's CONFIDENCE_THRESHOLD).

Datasets (downloaded by scikit-learn on first run):
  lfw       Labeled Faces in the Wild: news photos of public figures with
            uncontrolled lighting and pose. The hard case.
  olivetti  AT&T / Olivetti faces: 40 people x 10 images, controlled
            lighting. The easy case, closer to a fixed webcam. Images are
            already cropped to the face, so Haar detection is skipped.

Protocol, repeated over several random splits (mean and std reported):
  - enroll K people, training on n_train images each
  - genuine test: n_test held-out images of each enrolled person
  - impostor test: images of people who were never enrolled; the right
    answer is "unknown" (rejected)

Usage (needs scikit-learn besides requirements.txt):
  python src/evaluate.py --dataset lfw
  python src/evaluate.py --dataset olivetti
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_model import CONFIDENCE_THRESHOLD, detect_faces  # noqa: E402  (same settings as the app)

FACE_SIZE = (200, 200)
SWEEP = list(range(20, 125, 5))  # LBPH accepts nearly everything well before 120

DEFAULTS = {
    #           enrolled, train/person, test/person, impostor images
    "lfw": dict(enrolled=10, train=20, test=10, impostors=500),
    "olivetti": dict(enrolled=30, train=5, test=5, impostors=None),  # None = all others
}


# ---------- datasets: return {person: [image, ...]} where image is a loader ----------

def load_lfw(data_home):
    from sklearn.datasets import fetch_lfw_people, get_data_home

    # Triggers the download; min_faces_per_person keeps the in-memory load small.
    fetch_lfw_people(data_home=data_home, min_faces_per_person=300, download_if_missing=True)
    root = Path(get_data_home(data_home)) / "lfw_home"
    folders = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("lfw")]
    if not folders:
        raise SystemExit(f"LFW images not found under {root}")
    people = {}
    for person_dir in sorted(folders[0].iterdir()):
        if person_dir.is_dir():
            files = sorted(person_dir.glob("*.jpg"))
            if files:
                people[person_dir.name] = files
    return people, True  # True = run Haar detection like the app does


def load_olivetti(data_home):
    from sklearn.datasets import fetch_olivetti_faces

    ds = fetch_olivetti_faces(data_home=data_home, download_if_missing=True)
    people = {}
    for img, label in zip(ds.images, ds.target):
        face = cv2.resize((img * 255).astype(np.uint8), FACE_SIZE)
        people.setdefault(f"s{label:02d}", []).append(face)
    return people, False


_crop_cache = {}


def face_crop(item, detect):
    """Return the 200x200 face the app would use, or None if no face is detected."""
    if not detect:
        return item
    if item not in _crop_cache:
        gray = cv2.imread(str(item), cv2.IMREAD_GRAYSCALE)
        faces = detect_faces(gray)
        if len(faces) == 0:
            _crop_cache[item] = None
        else:
            x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            _crop_cache[item] = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
    return _crop_cache[item]


# ---------- one random split ----------

def run_split(people, detect, cfg, seed):
    rng = np.random.default_rng(seed)
    need = cfg["train"] + cfg["test"]
    eligible = sorted(p for p, imgs in people.items() if len(imgs) >= need)
    if len(eligible) < cfg["enrolled"]:
        raise SystemExit(f"Only {len(eligible)} people have >= {need} images")
    enrolled = list(rng.choice(eligible, cfg["enrolled"], replace=False))

    train_x, train_y, genuine_items = [], [], []
    train_missed = 0
    for label, person in enumerate(enrolled):
        imgs = people[person]
        order = rng.permutation(len(imgs))
        for i in order[:cfg["train"]]:
            crop = face_crop(imgs[i], detect)
            if crop is None:
                train_missed += 1
                continue
            train_x.append(crop)
            train_y.append(label)
        genuine_items += [(label, imgs[i]) for i in order[cfg["train"]:need]]

    others = [img for p, imgs in people.items() if p not in enrolled for img in imgs]
    n_imp = len(others) if cfg["impostors"] is None else min(cfg["impostors"], len(others))
    impostor_items = [others[i] for i in rng.choice(len(others), n_imp, replace=False)]

    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(train_x, np.array(train_y, dtype=np.int32))

    latencies = []

    def predict(item):
        if detect:
            _crop_cache.pop(item, None)  # time detection too, not a cache hit
        t0 = time.perf_counter()
        crop = face_crop(item, detect)
        result = None if crop is None else model.predict(crop)
        latencies.append((time.perf_counter() - t0) * 1000)
        return result

    # genuine: (true_label, predicted_label, confidence) or None if no face found
    genuine = []
    for label, item in genuine_items:
        r = predict(item)
        genuine.append(None if r is None else (label, r[0], r[1]))
    impostor = []
    for item in impostor_items:
        r = predict(item)
        impostor.append(None if r is None else r[1])

    return dict(
        enrolled=enrolled,
        train_images=len(train_x),
        train_detection_misses=train_missed,
        genuine=genuine,
        impostor=impostor,
        latency_ms=latencies,
    )


def metrics(split, t):
    g, imp = split["genuine"], split["impostor"]
    detected = [x for x in g if x is not None]
    correct = sum(1 for true, pred, conf in detected if pred == true and conf <= t)
    wrong = sum(1 for true, pred, conf in detected if pred != true and conf <= t)
    false_acc = sum(1 for conf in imp if conf is not None and conf <= t)
    return dict(
        tar=correct / len(g),             # enrolled person recognized as themselves
        misid=wrong / len(g),             # enrolled person logged as someone else
        frr=1 - (correct + wrong) / len(g),  # enrolled person rejected (incl. no face found)
        far=false_acc / len(imp),         # stranger logged as an enrolled person
    )


def summarize(values):
    a = np.array(values, dtype=float)
    return dict(mean=float(a.mean()), std=float(a.std()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DEFAULTS, default="lfw")
    ap.add_argument("--enrolled", type=int)
    ap.add_argument("--train", type=int, help="training images per enrolled person")
    ap.add_argument("--test", type=int, help="test images per enrolled person")
    ap.add_argument("--impostors", type=int, help="impostor images per split")
    ap.add_argument("--seeds", type=int, default=5, help="number of random splits")
    ap.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD, help="LBPH threshold to report (default: the app's)")
    ap.add_argument("--data-home", help="where scikit-learn stores downloaded datasets")
    ap.add_argument("--out", help="write full results as JSON here")
    args = ap.parse_args()

    cfg = dict(DEFAULTS[args.dataset])
    for k in ("enrolled", "train", "test", "impostors"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)

    loader = load_lfw if args.dataset == "lfw" else load_olivetti
    people, detect = loader(args.data_home)
    print(f"{args.dataset}: {len(people)} people, {sum(map(len, people.values()))} images; "
          f"config {cfg}, {args.seeds} splits")

    splits = []
    for seed in range(args.seeds):
        s = run_split(people, detect, cfg, seed)
        splits.append(s)
        m = metrics(s, args.threshold)
        print(f"  split {seed}: TAR {m['tar']:.3f}  misID {m['misid']:.3f}  FAR {m['far']:.3f}")

    def det_rate(key):
        vals = [x for s in splits for x in s[key]]
        return sum(x is not None for x in vals) / len(vals)

    rank1 = [
        sum(p == t for t, p, _ in d) / len(d)
        for d in ([x for x in s["genuine"] if x is not None] for s in splits)
    ]
    at_thr = {k: summarize([metrics(s, args.threshold)[k] for s in splits])
              for k in ("tar", "misid", "frr", "far")}
    sweep = []
    for t in SWEEP:
        ms = [metrics(s, t) for s in splits]
        sweep.append(dict(threshold=t, **{k: float(np.mean([m[k] for m in ms])) for k in ms[0]}))
    lat = np.array([x for s in splits for x in s["latency_ms"]])

    n_gen = len(splits[0]["genuine"])
    n_imp = len(splits[0]["impostor"])
    report = dict(
        dataset=args.dataset,
        config=cfg,
        seeds=args.seeds,
        threshold=args.threshold,
        per_split=dict(enrolled_people=cfg["enrolled"], genuine_tests=n_gen, impostor_tests=n_imp),
        face_detection_rate=dict(genuine=det_rate("genuine"), impostor=det_rate("impostor")) if detect else None,
        rank1_identification=summarize(rank1),
        at_threshold=at_thr,
        sweep=sweep,
        latency_ms=dict(p50=float(np.percentile(lat, 50)), p95=float(np.percentile(lat, 95))),
    )

    pct = lambda d: f"{d['mean'] * 100:5.1f}% ± {d['std'] * 100:.1f}"
    print(f"\nPer split: {cfg['enrolled']} enrolled people, {n_gen} genuine test images, {n_imp} impostor images")
    if detect:
        fd = report["face_detection_rate"]
        print(f"Face detected:              genuine {fd['genuine']:.1%}, impostor {fd['impostor']:.1%}")
    print(f"Rank-1 identification:      {pct(report['rank1_identification'])}  (detected faces, no threshold)")
    print(f"At threshold {args.threshold:g}:")
    print(f"  recognized correctly:     {pct(at_thr['tar'])}")
    print(f"  logged as wrong person:   {pct(at_thr['misid'])}")
    print(f"  rejected (incl. no face): {pct(at_thr['frr'])}")
    print(f"  stranger accepted (FAR):  {pct(at_thr['far'])}")
    print("Threshold sweep (mean):  thr   TAR    misID   FAR")
    for row in sweep[::2]:
        print(f"                         {row['threshold']:4d}  {row['tar']:.3f}  {row['misid']:.3f}  {row['far']:.3f}")
    print(f"Per-image latency (detect + predict): p50 {report['latency_ms']['p50']:.1f} ms, "
          f"p95 {report['latency_ms']['p95']:.1f} ms")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
