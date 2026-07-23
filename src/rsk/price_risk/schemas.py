"""StructType for the ``price_risk.asset_revenue_risk`` table."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from rsk.schemas import RSK_METADATA_FIELDS

ASSET_REVENUE_RISK_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("capacity_mw", DoubleType(), nullable=False),
        StructField("expected_revenue_usd", DoubleType(), nullable=False),
        StructField("downside_revenue_usd", DoubleType(), nullable=False),
        StructField("revenue_at_risk_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {"asset_revenue_risk": ASSET_REVENUE_RISK_SCHEMA}
