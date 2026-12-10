"""Fusion and persistent per-round submission budget."""
import sqlite3
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    key: tuple
    box: tuple
    frame: object
    weight: float


def winner(reads):
    groups = defaultdict(list)
    unique = {read.frame.frame_id: read for read in reads}
    for read in unique.values():
        groups[read.key].append(read)
    scores = sorted(
        ((sum(r.weight for r in group), group) for group in groups.values()),
        key=lambda item: item[0], reverse=True,
    )
    if not scores:
        return None
    score, group = scores[0]
    total = sum(item[0] for item in scores)
    second = scores[1][0] if len(scores) > 1 else 0
    if len({r.frame.frame_id for r in group}) >= 3 and score / total >= .70:
        if (score - second) / total >= .20:
            return max(group, key=lambda r: r.weight)
    return None


class Ledger:
    """Default policy: one NEW packet per confirmed unique number."""
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS attempts (
                session TEXT, number INTEGER, sent REAL, submission TEXT,
                state TEXT NOT NULL DEFAULT 'reserved', PRIMARY KEY (session, number)
            )
        """)

    def reserve(self, session, number, now, submission):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute(
                "SELECT 1 FROM attempts WHERE session=? AND number=?", (session, number)
            ).fetchone():
                return "duplicate"
            count = self.db.execute(
                "SELECT COUNT(*) FROM attempts WHERE session=? AND sent>?",
                (session, now - 61),
            ).fetchone()[0]
            if count >= 30:
                return "wait"
            self.db.execute(
                "INSERT INTO attempts(session,number,sent,submission) VALUES (?,?,?,?)",
                (session, number, now, submission),
            )
        return "reserved"

    def mark(self, submission, state):
        with self.db:
            self.db.execute(
                "UPDATE attempts SET state=? WHERE submission=?", (state, submission)
            )

