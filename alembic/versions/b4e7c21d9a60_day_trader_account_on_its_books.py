"""the day-trader's books name their account

Revision ID: b4e7c21d9a60
Revises: 8c1698744c43
Create Date: 2026-12-15 20:00:00.000000

``trades`` and ``daily_pnl`` were written when the day-trader only ever had
one account. Live money is a second one, and its balance must not be measured
against the paper account's. Every row so far is the paper account's.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b4e7c21d9a60"
down_revision: str | Sequence[str] | None = "8c1698744c43"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    for table in ("trades", "daily_pnl"):
        op.add_column(
            table, sa.Column("account", sa.String(), nullable=False, server_default="paper")
        )
    op.drop_constraint("daily_pnl_date_key", "daily_pnl", type_="unique")
    op.create_unique_constraint("daily_pnl_account_date_key", "daily_pnl", ["account", "date"])


def downgrade() -> None:
    """Downgrade schema (refused by the unique date once both accounts have a day)."""
    op.drop_constraint("daily_pnl_account_date_key", "daily_pnl", type_="unique")
    op.create_unique_constraint("daily_pnl_date_key", "daily_pnl", ["date"])
    for table in ("trades", "daily_pnl"):
        op.drop_column(table, "account")
