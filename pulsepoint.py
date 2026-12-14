import argparse
import math
import random
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DB_PATH = "pulsepoint.db"


@dataclass
class CheckInRecord:
    checkin_id: int
    user_id: int
    resting_hr: int
    sleep_hours: float
    step_count: int
    energy_score: int
    recorded_at: str


# 1. Relational Database Layer (3NF, CHECK constraints, Composite Index)
def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # SQLite requires explicit activation of foreign key constraints per connection
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL CHECK (length(trim(display_name)) > 0),
            profile_note TEXT,
            created_at   TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS daily_checkins (
            checkin_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL,
            resting_hr   INTEGER NOT NULL CHECK (resting_hr BETWEEN 35 AND 200),
            sleep_hours  REAL    NOT NULL CHECK (sleep_hours BETWEEN 0.0 AND 24.0),
            step_count   INTEGER NOT NULL CHECK (step_count >= 0),
            energy_score INTEGER NOT NULL CHECK (energy_score BETWEEN 1 AND 5),
            recorded_at  TEXT    NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_checkins_user_time
            ON daily_checkins(user_id, recorded_at DESC);
        """
    )
    conn.commit()


def create_user(conn: sqlite3.Connection, display_name: str, profile_note: str = "") -> int:
    cur = conn.execute(
        "INSERT INTO users (display_name, profile_note) VALUES (?, ?);",
        (display_name.strip(), profile_note.strip()),
    )
    conn.commit()
    return int(cur.lastrowid)


def log_checkin(
    conn: sqlite3.Connection,
    user_id: int,
    resting_hr: int,
    sleep_hours: float,
    step_count: int,
    energy_score: int,
    recorded_at: Optional[str] = None,
) -> int:
    if recorded_at:
        cur = conn.execute(
            """
            INSERT INTO daily_checkins (user_id, resting_hr, sleep_hours, step_count, energy_score, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (user_id, resting_hr, sleep_hours, step_count, energy_score, recorded_at),
        )
    else:
        cur = conn.execute(
            """
            INSERT INTO daily_checkins (user_id, resting_hr, sleep_hours, step_count, energy_score)
            VALUES (?, ?, ?, ?, ?);
            """,
            (user_id, resting_hr, sleep_hours, step_count, energy_score),
        )
    conn.commit()
    return int(cur.lastrowid)


def fetch_user_history(conn: sqlite3.Connection, user_id: int, limit: int = 30) -> List[CheckInRecord]:
    rows = conn.execute(
        """
        SELECT checkin_id, user_id, resting_hr, sleep_hours, step_count, energy_score, recorded_at
        FROM daily_checkins
        WHERE user_id = ?
        ORDER BY recorded_at DESC, checkin_id DESC
        LIMIT ?;
        """,
        (user_id, limit),
    ).fetchall()
    return [CheckInRecord(**dict(r)) for r in rows]


# 2. Pure-Python Autoencoder (4 -> 2 -> 4) for Multivariate Pattern Reconstruction
class CompactAutoencoder:
    """
    Lightweight 1-hidden-layer Autoencoder trained via stochastic gradient descent.
    Compresses 4 everyday recovery metrics into 2 latent factors and measures
    reconstruction Mean Squared Error (MSE) to spot unusual combinations.
    """

    def __init__(self, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-0.4, 0.4) for _ in range(4)] for _ in range(2)]
        self.b1 = [0.0, 0.0]
        self.w2 = [[rng.uniform(-0.4, 0.4) for _ in range(2)] for _ in range(4)]
        self.b2 = [0.0, 0.0, 0.0, 0.0]

    @staticmethod
    def _normalise(row: CheckInRecord) -> List[float]:
        return [
            min(1.0, max(0.0, (row.resting_hr - 40.0) / 100.0)),
            min(1.0, max(0.0, row.sleep_hours / 12.0)),
            min(1.0, max(0.0, row.step_count / 15000.0)),
            min(1.0, max(0.0, (row.energy_score - 1.0) / 4.0)),
        ]

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    def forward(self, x: List[float]) -> Tuple[List[float], List[float]]:
        hidden = [
            self._sigmoid(sum(self.w1[h][i] * x[i] for i in range(4)) + self.b1[h])
            for h in range(2)
        ]
        out = [
            self._sigmoid(sum(self.w2[o][h] * hidden[h] for h in range(2)) + self.b2[o])
            for o in range(4)
        ]
        return hidden, out

    def fit(self, records: List[CheckInRecord], epochs: int = 250, lr: float = 0.25) -> None:
        if len(records) < 3:
            return
        dataset = [self._normalise(r) for r in records]
        for _ in range(epochs):
            for x in dataset:
                h, out = self.forward(x)
                d_out = [(out[o] - x[o]) * out[o] * (1.0 - out[o]) for o in range(4)]
                d_hid = [
                    sum(d_out[o] * self.w2[o][j] for o in range(4)) * h[j] * (1.0 - h[j])
                    for j in range(2)
                ]
                for o in range(4):
                    for j in range(2):
                        self.w2[o][j] -= lr * d_out[o] * h[j]
                    self.b2[o] -= lr * d_out[o]
                for j in range(2):
                    for i in range(4):
                        self.w1[j][i] -= lr * d_hid[j] * x[i]
                    self.b1[j] -= lr * d_hid[j]

    def reconstruction_error(self, record: CheckInRecord) -> float:
        x = self._normalise(record)
        _, out = self.forward(x)
        return round(sum((x[i] - out[i]) ** 2 for i in range(4)) / 4.0, 5)


# 3. Interpretable Baseline & Trend Analysis (Plain Queen's English)
def analyse_latest_checkin(history: List[CheckInRecord]) -> Dict:
    if len(history) < 2:
        return {
            "status": "BASELINE_BUILDING",
            "summary": "Keep logging daily check-ins—at least 2 entries are needed to establish your personal baseline.",
            "reconstruction_mse": 0.0,
        }

    latest = history[0]
    baseline = history[1:]

    ae = CompactAutoencoder()
    ae.fit(baseline)
    mse = ae.reconstruction_error(latest)

    def mean_std(vals: List[float]) -> Tuple[float, float]:
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals))
        return mu, max(0.5, math.sqrt(var))

    hr_mu, hr_sd = mean_std([float(r.resting_hr) for r in baseline])
    sl_mu, sl_sd = mean_std([r.sleep_hours for r in baseline])

    hr_z = (latest.resting_hr - hr_mu) / hr_sd
    sl_z = (latest.sleep_hours - sl_mu) / sl_sd

    notes: List[str] = []
    if hr_z >= 1.8:
        notes.append(
            f"Resting heart rate ({latest.resting_hr} bpm) is noticeably above your usual {hr_mu:.0f} bpm baseline."
        )
    if sl_z <= -1.5:
        notes.append(
            f"Sleep duration ({latest.sleep_hours:.1f} hrs) is well below your {sl_mu:.1f} hr average."
        )
    if latest.energy_score <= 2 and mse > 0.035:
        notes.append("Low energy combined with shifted recovery metrics suggests a rest or lighter activity day.")

    if not notes:
        return {
            "status": "STEADY_BASELINE",
            "summary": f"Within your normal personal range (avg resting HR {hr_mu:.0f} bpm, sleep {sl_mu:.1f} hrs).",
            "reconstruction_mse": mse,
        }

    return {
        "status": "SHIFT_DETECTED",
        "summary": " ".join(notes),
        "reconstruction_mse": mse,
    }


def seed_demo_data(conn: sqlite3.Connection) -> int:
    uid = create_user(conn, "Postgraduate Researcher", "Exam & thesis writing baseline")
    samples = [
        (61, 7.6, 8400, 4, "2026-12-08 07:30:00"),
        (60, 7.8, 9100, 5, "2026-12-09 07:25:00"),
        (63, 7.2, 7600, 4, "2026-12-10 07:40:00"),
        (62, 7.5, 8100, 4, "2026-12-11 07:35:00"),
        (76, 4.8, 2900, 2, "2026-12-12 08:10:00"),
    ]
    for hr, sl, steps, energy, ts in samples:
        log_checkin(conn, uid, hr, sl, steps, energy, ts)
    return uid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PULSEPOINT // Relational Wellness & Baseline Engine")
    parser.add_argument("--seed", action="store_true", help="Initialise SQLite DB with sample check-ins")
    args = parser.parse_args()

    connection = get_connection()
    init_schema(connection)
    if args.seed:
        user_id = seed_demo_data(connection)
        records = fetch_user_history(connection, user_id)
        report = analyse_latest_checkin(records)
        print(f"Seeded user_id={user_id} | Status: {report['status']} | MSE: {report['reconstruction_mse']}")
        print(f"Summary: {report['summary']}")