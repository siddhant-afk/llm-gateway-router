"""add demo usage table

Revision ID: c3d1f0a27b64
Revises: 49b134012f53
Create Date: 2026-12-28 20:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c3d1f0a27b64'
down_revision: Union[str, Sequence[str], None] = '49b134012f53'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('demo_usage',
    sa.Column('day', sa.String(length=10), nullable=False),
    sa.Column('kind', sa.String(length=20), nullable=False),
    sa.Column('count', sa.Integer(), nullable=False),
    sa.PrimaryKeyConstraint('day', 'kind')
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table('demo_usage')
