import sqlite3
import os

DB_PATH = "models/nids.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT,
            packet_id  INTEGER,
            prediction TEXT,
            true_label TEXT,
            category   TEXT,
            confidence REAL
        )
    """)
    conn.commit()
    conn.close()

def save_alert(timestamp, packet_id, prediction, true_label, category, confidence):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO alerts (timestamp, packet_id, prediction, true_label, category, confidence)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (timestamp, packet_id, prediction, true_label, category, confidence))
    conn.commit()
    conn.close()

def get_alerts(limit=200):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()
    return rows

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM alerts")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM alerts WHERE prediction='ATTACK'")
    attacks = c.fetchone()[0]
    c.execute("SELECT category, COUNT(*) FROM alerts WHERE prediction='ATTACK' GROUP BY category")
    cats = dict(c.fetchall())
    conn.close()
    return {"total": total, "attacks": attacks, "normals": total - attacks, "categories": cats}

if __name__ == "__main__":
    init_db()
    print("[+] Database initialized at", DB_PATH)
