from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine
)
from sqlalchemy.orm import DeclarativeBase

from config import DATABASE_URL, ConfigError

# Some async drivers raise a plain OSError when they can't reach the server.
DATABASE_ERRORS = (SQLAlchemyError, OSError)


def create_engine(url : str) -> AsyncEngine:
    try:
        # hide_parameters keeps values such as key hashes out of error logs.
        return create_async_engine(url, hide_parameters=True)
    except ModuleNotFoundError as exc:
        raise ConfigError(
            f"DATABASE_URL needs the {exc.name} package, which isn't installed."
        ) from None
    except (SQLAlchemyError, ValueError):
        # The original error may contain the URL, and so its password.
        raise ConfigError(
            "DATABASE_URL must be a SQLAlchemy URL with an async driver, "
            "such as sqlite+aiosqlite:///./gateway.db."
        ) from None


engine = create_engine(DATABASE_URL)

SessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False
)

class Base(DeclarativeBase):
    pass
