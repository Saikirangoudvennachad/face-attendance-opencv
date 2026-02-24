import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("attendance.db")


def connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    with connect() as con:
        cur = con.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """)
        con.commit()


def add_user(name: str) -> int:
    with connect() as con:
        cur = con.cursor()
        cur.execute("INSERT OR IGNORE INTO users(name) VALUES (?)", (name.strip(),))
        con.commit()
        cur.execute("SELECT id FROM users WHERE name = ?", (name.strip(),))
        row = cur.fetchone()
        return int(row[0])


def get_user_id(name: str):
    with connect() as con:
        cur = con.cursor()
        cur.execute("SELECT id FROM users WHERE name = ?", (name.strip(),))
        row = cur.fetchone()
        return int(row[0]) if row else None


def list_users():
    with connect() as con:
        cur = con.cursor()
        cur.execute("SELECT id, name FROM users ORDER BY name")
        return cur.fetchall()


def log_attendance(user_id: int):
    ts = datetime.utcnow().isoformat(timespec="seconds")
    with connect() as con:
        cur = con.cursor()
        cur.execute(
            "INSERT INTO attendance(user_id, timestamp) VALUES (?, ?)",
            (user_id, ts),
        )
        con.commit()


def recent_attendance(limit: int = 10):
    with connect() as con:
        cur = con.cursor()
        cur.execute("""
        SELECT a.timestamp, u.name
        FROM attendance a
        JOIN users u ON a.user_id = u.id
        ORDER BY a.timestamp DESC
        LIMIT ?
        """, (limit,))
        return cur.fetchall()