from datetime import datetime, timezone

from sqlalchemy import DateTime, Integer, String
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