from __future__ import annotations

from alembic import op


revision = "20260508_0003"
down_revision = "20260508_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE embeddings
        ALTER COLUMN embedding_values TYPE vector(384)
        USING (
            ('[' || trim(both '[]' from embedding_values::text) || repeat(',0', 128) || ']')::vector(384)
        )
        """
    )
    op.execute("UPDATE embeddings SET dimensions = 384 WHERE dimensions = 256")


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE embeddings
        ALTER COLUMN embedding_values TYPE vector(256)
        USING (
            ('[' || array_to_string((string_to_array(trim(both '[]' from embedding_values::text), ','))[1:256], ',') || ']')::vector(256)
        )
        """
    )
    op.execute("UPDATE embeddings SET dimensions = 256 WHERE dimensions = 384")
