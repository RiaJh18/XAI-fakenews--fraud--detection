"""Prediction / audit log. SQLite by default, PostgreSQL when DATABASE_URL points to it."""
import datetime as dt
import json

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Session

from .config import DATABASE_URL


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc), index=True)
    module = Column(String(16), index=True)          # "news" | "txn"
    label = Column(String(32), index=True)
    score = Column(Float)
    threshold = Column(Float)
    latency_ms = Column(Float)
    input_json = Column(Text)
    explanation_json = Column(Text)
    true_label = Column(String(32), nullable=True)   # optional ground truth (simulator / analyst feedback)

    def as_dict(self, full: bool = False):
        d = {"id": self.id, "created_at": self.created_at.isoformat(), "module": self.module, "label": self.label,
             "score": self.score, "threshold": self.threshold, "latency_ms": self.latency_ms, "true_label": self.true_label}
        if full:
            d["input"] = json.loads(self.input_json)
            d["explanation"] = json.loads(self.explanation_json)
        return d


_engine = None


def engine():
    global _engine
    if _engine is None:
        kw = {"connect_args": {"check_same_thread": False}} if DATABASE_URL.startswith("sqlite") else {}
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True, **kw)
        Base.metadata.create_all(_engine)
    return _engine


def save(**kw) -> Prediction:
    with Session(engine(), expire_on_commit=False) as s:
        p = Prediction(**kw); s.add(p); s.commit(); return p


def get(pid: int):
    with Session(engine()) as s:
        p = s.get(Prediction, pid)
        return p.as_dict(full=True) if p else None


def history(module=None, limit=100):
    with Session(engine()) as s:
        q = select(Prediction).order_by(Prediction.id.desc()).limit(limit)
        if module:
            q = q.where(Prediction.module == module)
        return [p.as_dict() for p in s.scalars(q)]


def stats():
    with Session(engine()) as s:
        rows = s.execute(select(Prediction.module, Prediction.label, func.count(), func.avg(Prediction.latency_ms))
                         .group_by(Prediction.module, Prediction.label)).all()
        return [{"module": m, "label": l, "count": c, "avg_latency_ms": round(a or 0, 2)} for m, l, c, a in rows]
