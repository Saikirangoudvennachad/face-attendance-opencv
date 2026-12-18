# Face Recognition Attendance System

A desktop attendance app that lets you enroll users via webcam and mark attendance using face recognition.

## Tech
Python, OpenCV (Haar cascade detection + LBPH recognition), Tkinter, SQLite

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/app.py
```

## How to use
1) Enter your name and click **Enroll User** (look at the camera for a few seconds).
2) Click **Train Model** (creates an LBPH model locally).
3) Click **Mark Attendance** to recognize and log attendance.

Tip: Good lighting improves accuracy.

## Accuracy

The recognizer was evaluated offline on two public face datasets with
[`src/evaluate.py`](src/evaluate.py). The script runs the app's own pipeline
(Haar detection, largest face, 200×200 grayscale crop, LBPH, confidence
threshold), so no webcam or volunteers are needed. Each figure is the mean ± std
over 5 random splits. Every split tests enrolled people on held-out images, and
tests **people who were never enrolled**, who should be rejected.

| | LFW (news photos, uncontrolled) | Olivetti / AT&T (controlled lighting) |
|---|---|---|
| Per split | 10 people enrolled × 20 training images; 100 test images of them; 500 images of non-enrolled people | 30 people enrolled × 5 training images; 150 test images of them; 100 images of non-enrolled people |
| Face detected | 99.0% | n/a (pre-cropped) |
| Rank-1 identification (no threshold) | 75.5% ± 5.3 | 96.9% ± 1.4 |
| **At threshold 45 (current)** | | |
| Enrolled person recognized | 11.0% ± 3.0 | 82.1% ± 3.8 |
| Enrolled person logged as someone else | 0.2% ± 0.4 | 0.0% |
| Non-enrolled person accepted | **0.2% ± 0.1** | **0.0%** |
| *At threshold 65 (original)* | | |
| *Enrolled person recognized* | *69.0%* | *96.9%* |
| *Non-enrolled person accepted* | ***69.6%*** | ***85.6%*** |
| Time per image (detect + recognize, Apple M4) | 16 ms (p95 18 ms) | 5 ms |

**Why the threshold changed from 65 to 45.** At 65, most faces of people who
were never enrolled were accepted as an enrolled person, so almost anyone
could mark attendance. At 45 that falls to 0–0.2% per image. The cost is that
fewer single images of enrolled people pass, especially in uncontrolled
conditions like LFW. In the app, **Mark Attendance** checks up to 35 webcam
frames and accepts the best match. That makes it easier for an enrolled person
to get through, but it also gives a stranger 35 chances, so a strict per-image
threshold matters. The threshold is `CONFIDENCE_THRESHOLD` in
[`src/face_model.py`](src/face_model.py).

**Limits.** These datasets are not a webcam in a room. LFW varies pose and
lighting far more than a fixed webcam does. Olivetti images are 64×64 and are
upscaled, which shifts LBPH distances. Before relying on the app, run a field
test: a few people enroll, come back on another day under different lighting,
and a few people who never enrolled try to mark attendance.

Full results, including a threshold sweep from 20 to 120, are in
[`results/`](results/). To reproduce (scikit-learn downloads the datasets,
about 200 MB for LFW):

```bash
pip install -r requirements-eval.txt
python src/evaluate.py --dataset lfw --out results/lfw.json
python src/evaluate.py --dataset olivetti --out results/olivetti.json
```
