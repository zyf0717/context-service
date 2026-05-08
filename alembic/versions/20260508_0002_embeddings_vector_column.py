from __future__ import annotations

from alembic import op


revision = "20260508_0002"
down_revision = "20260508_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE embeddings
        ALTER COLUMN embedding_values TYPE vector(256)
        USING ('[' || array_to_string(embedding_values, ',') || ']')::vector(256)
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE embeddings
        ALTER COLUMN embedding_values TYPE double precision[]
        USING translate(embedding_values::text, '[]', '{}')::double precision[]
        """
    )
