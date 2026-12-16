"""the day trader's drawdown breaker keeps its trip

Revision ID: c5d80e3f1b72
Revises: b4e7c21d9a60
Create Date: 2026-12-16 02:30:00.000000

One row per day-trader account (core/drawdown.py).
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c5d80e3f1b72"
down_revision: str | Sequence[str] | None = "b4e7c21d9a60"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "drawdown_breaker",
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("tripped_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reason", sa.String(), nullable=True),
        sa.Column("resumed_on", sa.Date(), nullable=True),
        sa.Column("resumed_by", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("account"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("drawdown_breaker")
