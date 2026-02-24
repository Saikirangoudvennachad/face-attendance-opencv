# Face Recognition Attendance System

A desktop attendance app that lets you enroll users via webcam and mark attendance using face recognition.

## Tech
Python, OpenCV (LBPH), Tkinter, SQLite

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/app.py

## How to use
1) Enter your name and click **Enroll User** (look at the camera for a few seconds).
2) Click **Train Model** (creates an LBPH model locally).
3) Click **Mark Attendance** to recognize and log attendance.

Tip: Good lighting improves accuracy.