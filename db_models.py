from datetime import datetime, timezone

from sqlalchemy import DateTime, Integer, String, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from database import Base

class UsageRecord(Base):
    __tablename__ = "usage_records"

    id : Mapped[int] = mapped_column(Integer, primary_key=True)
    model : Mapped[str] = mapped_column(String(100), nullable=False)
    prompt_tokens : Mapped[int] = mapped_column(Integer, nullable=False)
    completion_tokens : Mapped[int] = mapped_column(Integer, nullable=False)
    total_tokens : Mapped[int] = mapped_column(Integer, nullable=False)
    created_at : Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default= lambda : datetime.now(timezone.utc),
        nullable=False
    )
    client_id : Mapped[int | None] = mapped_column(
        ForeignKey("api_clients.id"),
        nullable=True
    )

class APIClient(Base):
    __tablename__ = "api_clients"

    id : Mapped[int] = mapped_column(Integer, primary_key=True)
    name : Mapped[str] = mapped_column(String(100), nullable=False)
    key_hash : Mapped[str] = mapped_column(
        String(64),
        unique=True,
        index=True,
        nullable=False
    )

    is_active : Mapped[bool] = mapped_column(default=True, nullable=False)


    monthly_token_limit : Mapped[int] = mapped_column(
        Integer,
        default=100_000,
        server_default="100000",
        nullable=False
    )

    requests_per_minute : Mapped[int] = mapped_column(
        Integer,default=5,server_default="5", nullable=False
    )

    created_at : Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default= lambda : datetime.now(timezone.utc),
        nullable=False
    )


class DemoUsage(Base):
    """How much of the public demo's daily caps has been used."""
    __tablename__ = "demo_usage"

    day : Mapped[str] = mapped_column(String(10), primary_key=True)
    kind : Mapped[str] = mapped_column(String(20), primary_key=True)
    count : Mapped[int] = mapped_column(Integer, nullable=False)
