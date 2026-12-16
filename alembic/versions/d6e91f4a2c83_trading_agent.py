"""the trading agent: sessions, steps, positions, orders, watches

Revision ID: d6e91f4a2c83
Revises: c5d80e3f1b72
Create Date: 2026-12-16 05:00:00.000000

The books of agent/ (the agent on its own paper account, and its twin).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d6e91f4a2c83"
down_revision: str | Sequence[str] | None = "c5d80e3f1b72"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "agent_sessions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("book", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("trigger", sa.String(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("started_at", _TZ, nullable=False),
        sa.Column("finished_at", _TZ, nullable=True),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("prompt_version", sa.String(), nullable=False),
        sa.Column("equity", sa.Float(), nullable=True),
        sa.Column("turns", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cache_read_tokens", sa.Integer(), nullable=False),
        sa.Column("cache_write_tokens", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("summary", sa.String(), nullable=True),
        sa.Column("error", sa.String(), nullable=True),
    )
    op.create_index("ix_agent_sessions_book_started", "agent_sessions", ["book", "started_at"])

    op.create_table(
        "agent_steps",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.Integer(), sa.ForeignKey("agent_sessions.id"), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("at", _TZ, nullable=False),
        sa.Column("tool", sa.String(), nullable=True),
        sa.Column("args", JSONB(), nullable=True),
        sa.Column("output", sa.String(), nullable=True),
        sa.Column("is_error", sa.Boolean(), nullable=False),
        sa.Column("elapsed_ms", sa.Integer(), nullable=False),
    )
    op.create_index("ix_agent_steps_session_seq", "agent_steps", ["session_id", "seq"])

    op.create_table(
        "agent_positions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("book", sa.String(), nullable=False),
        sa.Column("symbol", sa.String(), nullable=False),
        sa.Column("sector", sa.String(), nullable=True),
        sa.Column("opened_at", _TZ, nullable=False),
        sa.Column(
            "opened_session", sa.Integer(), sa.ForeignKey("agent_sessions.id"), nullable=True
        ),
        sa.Column("quantity", sa.Float(), nullable=False),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("initial_stop", sa.Float(), nullable=False),
        sa.Column("stop_loss", sa.Float(), nullable=False),
        sa.Column("target_price", sa.Float(), nullable=True),
        sa.Column("review_on", sa.Date(), nullable=False),
        sa.Column("thesis", sa.String(), nullable=False),
        sa.Column("invalidation", sa.String(), nullable=False),
        sa.Column("high_water", sa.Float(), nullable=False),
        sa.Column("screen_as_of", sa.Date(), nullable=True),
        sa.Column("splits_through", sa.Date(), nullable=True),
        sa.Column("closed_at", _TZ, nullable=True),
        sa.Column(
            "closed_session", sa.Integer(), sa.ForeignKey("agent_sessions.id"), nullable=True
        ),
        sa.Column("exit_price", sa.Float(), nullable=True),
        sa.Column("exit_kind", sa.String(), nullable=True),
        sa.Column("exit_reason", sa.String(), nullable=True),
    )
    op.create_index(
        "uq_agent_positions_open",
        "agent_positions",
        ["book", "symbol"],
        unique=True,
        postgresql_where=sa.text("closed_at IS NULL"),
    )

    op.create_table(
        "agent_orders",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("book", sa.String(), nullable=False),
        sa.Column("session_id", sa.Integer(), sa.ForeignKey("agent_sessions.id"), nullable=True),
        sa.Column("position_id", sa.Integer(), sa.ForeignKey("agent_positions.id"), nullable=True),
        sa.Column("client_order_id", sa.String(), nullable=False),
        sa.Column("submitted_at", _TZ, nullable=False),
        sa.Column("symbol", sa.String(), nullable=False),
        sa.Column("side", sa.String(), nullable=False),
        sa.Column("quantity", sa.Float(), nullable=False),
        sa.Column("est_price", sa.Float(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("broker_order_id", sa.String(), nullable=True),
        sa.Column("filled_quantity", sa.Float(), nullable=True),
        sa.Column("filled_price", sa.Float(), nullable=True),
        sa.Column("detail", JSONB(), nullable=True),
        sa.UniqueConstraint("client_order_id", name="uq_agent_orders_client_order_id"),
    )
    op.create_index("ix_agent_orders_book_submitted", "agent_orders", ["book", "submitted_at"])

    op.create_table(
        "agent_watches",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("book", sa.String(), nullable=False),
        sa.Column("session_id", sa.Integer(), sa.ForeignKey("agent_sessions.id"), nullable=True),
        sa.Column("created_at", _TZ, nullable=False),
        sa.Column("symbol", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("level", sa.Float(), nullable=True),
        sa.Column("due", sa.Date(), nullable=False),
        sa.Column("note", sa.String(), nullable=False),
        sa.Column("fired_at", _TZ, nullable=True),
        sa.Column("ended_at", _TZ, nullable=True),
    )
    op.create_index("ix_agent_watches_book_created", "agent_watches", ["book", "created_at"])


def downgrade() -> None:
    """Downgrade schema."""
    for table in (
        "agent_watches",
        "agent_orders",
        "agent_positions",
        "agent_steps",
        "agent_sessions",
    ):
        op.drop_table(table)
