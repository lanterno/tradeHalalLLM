"""the stock page: its numbers from SEC facts, and the models' readings

Revision ID: e7a1c9d3b5f2
Revises: d6e91f4a2c83
Create Date: 2026-12-19 12:00:00.000000

stock_numbers: one row per symbol (portfolio/stock_numbers.py), so a page
opens without asking the SEC and a sector's median is taken over the rows
already there. stock_readings: the deep dives and the notes, append-only, so a
stance can be scored later against what happened.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e7a1c9d3b5f2"
down_revision: str | Sequence[str] | None = "d6e91f4a2c83"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "stock_numbers",
        sa.Column("symbol", sa.String(), primary_key=True),
        sa.Column("cik", sa.Integer(), nullable=False),
        sa.Column("raw", JSONB(), nullable=False),
        sa.Column("computed_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "stock_readings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("symbol", sa.String(), nullable=False),
        sa.Column("layer", sa.String(), nullable=False),
        sa.Column("written_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("prompt_version", sa.String(), nullable=False),
        sa.Column("price", sa.Float(), nullable=True),
        sa.Column("stance", sa.String(), nullable=True),
        sa.Column("summary", sa.String(), nullable=False),
        sa.Column("body", sa.String(), nullable=False),
        sa.Column("basis", JSONB(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
    )
    op.create_index(
        "ix_stock_readings_symbol_layer_written",
        "stock_readings",
        ["symbol", "layer", "written_at"],
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_stock_readings_symbol_layer_written", table_name="stock_readings")
    op.drop_table("stock_readings")
    op.drop_table("stock_numbers")
