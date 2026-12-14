"""initial findings table

Revision ID: 0001_initial
Revises: 
Create Date: 2026-12-09
"""
from alembic import op
import sqlalchemy as sa

revision = '0001_initial'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'findings',
        sa.Column('id', sa.String(length=36), primary_key=True),
        sa.Column('run_id', sa.String(length=36), nullable=False, index=True),
        sa.Column('clip_kind', sa.Enum('good','defective', name='clip_kind'), nullable=False),
        sa.Column('track_id', sa.String(length=100), nullable=False),
        sa.Column('captured_at_utc', sa.DateTime(timezone=True), nullable=False),
        sa.Column('captured_at_ms', sa.Integer(), nullable=False),
        sa.Column('predicted_category', sa.Enum('crack','surface_bubbles','discoloration','glazing_defect','missing_paint','deformation','broken_piece', name='predicted_category'), nullable=False),
        sa.Column('model_score', sa.Float(), nullable=False),
        sa.Column('bbox', sa.JSON(), nullable=False),
        sa.Column('model_version', sa.String(length=100), nullable=False),
        sa.Column('evidence_path', sa.String(length=500), nullable=False),
        sa.Column('review_status', sa.Enum('pending','reviewed', name='review_status'), nullable=False),
        sa.Column('human_decision', sa.Enum('defect_confirmed','not_confirmed', name='human_decision'), nullable=True),
        sa.Column('human_category', sa.Enum('crack','surface_bubbles','discoloration','glazing_defect','missing_paint','deformation','broken_piece', name='human_category'), nullable=True),
        sa.Column('reviewed_at', sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("clip_kind = 'defective'", name='ck_findings_clip_defective_only'),
    )
    op.create_index('ix_findings_review_status', 'findings', ['review_status'])
    op.create_index('ix_findings_predicted_category', 'findings', ['predicted_category'])


def downgrade():
    op.drop_index('ix_findings_predicted_category', table_name='findings')
    op.drop_index('ix_findings_review_status', table_name='findings')
    op.drop_table('findings')
