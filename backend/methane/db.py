"""Database tables. SQLite by default; set DATABASE_URL to use PostgreSQL."""
import os

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from . import config as C


class Base(DeclarativeBase):
    pass


class Scene(Base):
    __tablename__ = "scenes"
    day: Mapped[str] = mapped_column(String(10), primary_key=True)
    coverage: Mapped[float] = mapped_column(Float)
    mean_xch4: Mapped[float] = mapped_column(Float)
    noise_ppb: Mapped[float] = mapped_column(Float)
    soundings: Mapped[int] = mapped_column(Integer)


class Hotspot(Base):
    __tablename__ = "hotspots"
    id: Mapped[int] = mapped_column(primary_key=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    place: Mapped[str] = mapped_column(String(80))
    pattern: Mapped[str] = mapped_column(String(12))
    days_detected: Mapped[int] = mapped_column(Integer)
    days_clear: Mapped[int] = mapped_column(Integer)
    days_no_data: Mapped[int] = mapped_column(Integer)
    max_confidence: Mapped[float] = mapped_column(Float)
    persistence: Mapped[float] = mapped_column(Float)
    persistence_low: Mapped[float] = mapped_column(Float)
    persistence_high: Mapped[float] = mapped_column(Float)
    history: Mapped[list] = mapped_column(JSON)
    detections: Mapped[list["Detection"]] = relationship(back_populates="hotspot", order_by="Detection.day")


class Detection(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(primary_key=True)
    hotspot_id: Mapped[int] = mapped_column(ForeignKey("hotspots.id"), index=True)
    day: Mapped[str] = mapped_column(ForeignKey("scenes.day"), index=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float, index=True)
    epistemic: Mapped[float] = mapped_column(Float)
    aleatoric: Mapped[float] = mapped_column(Float)
    mean_ppb: Mapped[float] = mapped_column(Float)
    peak_ppb: Mapped[float] = mapped_column(Float)
    rate: Mapped[float] = mapped_column(Float)
    rate_low: Mapped[float] = mapped_column(Float)
    rate_high: Mapped[float] = mapped_column(Float)
    area_km2: Mapped[float] = mapped_column(Float)
    n_cells: Mapped[int] = mapped_column(Integer)
    wind_speed: Mapped[float] = mapped_column(Float)
    wind_u: Mapped[float] = mapped_column(Float)
    wind_v: Mapped[float] = mapped_column(Float)
    albedo_corr: Mapped[float] = mapped_column(Float)
    surface_flag: Mapped[int] = mapped_column(Integer)
    cells: Mapped[list] = mapped_column(JSON)
    hotspot: Mapped[Hotspot] = relationship(back_populates="detections")


engine = create_engine(os.environ.get("DATABASE_URL", C.DB_URL))
Session = sessionmaker(engine)


def to_dict(row, skip=()):
    return {c.name: getattr(row, c.name) for c in row.__table__.columns if c.name not in skip}
