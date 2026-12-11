"""Content-addressed, bounded, non-executable reasoning artifacts."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sqlite3
from contextlib import closing

from .storage import canonical

MAX_ARTIFACT_BYTES=2*1024*1024
MAX_ARTIFACTS=16
MAX_TOTAL=16*1024*1024
DIGEST=re.compile(r"[a-f0-9]{64}")


class ReasoningArtifacts:
    def __init__(self,root):
        self.root=Path(root)
        if not self.root.is_dir() or self.root.is_symlink():
            raise ValueError("Reasoning requires an existing dedicated profile")
        self.path=self.root/"reasoning.sqlite3"
        if self.path.is_symlink():
            raise ValueError("Invalid reasoning artifact path")

    def connect(self,write=False):
        if write:
            return sqlite3.connect(self.path,timeout=10)
        if not self.path.is_file():
            raise ValueError("No reasoning artifacts")
        return sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)

    def save(self,kind,payload):
        if kind not in ("objective-v1","world-v1","simulator-v1","planning-v1","transfer-v1","tuning-v1","skill-refinement-v1","adaptive-strategy-v1","genre-qualification-v1","genre-qualification-v2","recorded-objectives-v1","visual-lifecycle-v1","operator-imitation-v1","external-comparison-v1","learning-search-v1","visual-subgoals-v1","longitudinal-curriculum-v1","active-learning-curves-v1","visual-robustness-v1","self-supervised-encoder-v1","advanced-dqn-ablations-v1","dueling-validation-v1","palette-learning-v1","strategic-learning-v1","extended-reference-v1","foreground-relative-v1","multisource-encoder-v1","few-shot-adaptation-v1","transfer-validation-v1","success-aware-replay-v1","causal-action-context-v1","adaptive-exploration-v1","learning-validation-v1","success-conversion-v1","causal-replication-v1","hybrid-success-conversion-v1","success-conversion-validation-v1") or not isinstance(payload,dict):
            raise ValueError("Invalid reasoning artifact")
        data=canonical(dict(kind=kind,payload=payload))
        size=len(data.encode())
        if size>MAX_ARTIFACT_BYTES:
            raise ValueError("Reasoning artifact byte budget exceeded")
        ident=sha256(data.encode()).hexdigest()
        with closing(self.connect(True)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY,data TEXT NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT CASE WHEN length(CAST(data AS BLOB))<=? THEN data END FROM artifacts WHERE id=?",
                           (MAX_ARTIFACT_BYTES,ident)).fetchone()
            if row:
                if row[0]!=data:
                    raise ValueError("Reasoning artifact corruption")
                return ident
            count,used=db.execute("SELECT COUNT(*),COALESCE(SUM(length(CAST(data AS BLOB))),0) FROM artifacts").fetchone()
            if count>=MAX_ARTIFACTS or used+size>MAX_TOTAL:
                raise ValueError("Reasoning storage budget exhausted")
            db.execute("INSERT INTO artifacts VALUES (?,?)",(ident,data))
        return ident

    def load(self,kind,ident):
        if not isinstance(ident,str) or not DIGEST.fullmatch(ident):
            raise ValueError("Invalid reasoning artifact identity")
        with closing(self.connect()) as db:
            row=db.execute("SELECT CASE WHEN length(CAST(data AS BLOB))<=? THEN data END FROM artifacts WHERE id=?",
                           (MAX_ARTIFACT_BYTES,ident)).fetchone()
        if not row or not isinstance(row[0],str) or sha256(row[0].encode()).hexdigest()!=ident:
            raise ValueError("Unknown, oversized or corrupted reasoning artifact")
        data=json.loads(row[0])
        if not isinstance(data,dict) or set(data)!={"kind","payload"} or data["kind"]!=kind or not isinstance(data["payload"],dict) or canonical(data)!=row[0]:
            raise ValueError("Reasoning artifact schema or kind differs")
        return data["payload"]
