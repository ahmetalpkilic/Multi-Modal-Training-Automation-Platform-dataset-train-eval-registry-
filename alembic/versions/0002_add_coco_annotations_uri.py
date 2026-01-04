"""add coco annotations uri

Revision ID: 0002_add_coco_annotations_uri
Revises: 0001_create_dataset_registry
Create Date: 2025-01-02 00:00:00
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0002_add_coco_annotations_uri"
down_revision = "0001_create_dataset_registry"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "dataset_versions",
        sa.Column("coco_annotations_uri", sa.String(length=2048), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("dataset_versions", "coco_annotations_uri")
