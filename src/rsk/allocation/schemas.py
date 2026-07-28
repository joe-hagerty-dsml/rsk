"""StructTypes for ``allocation.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from rsk.schemas import RSK_METADATA_FIELDS

ASSET_RATE_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("asset_type", StringType(), nullable=True),
        StructField("exposure_mw", DoubleType(), nullable=False),
        StructField("aal_usd", DoubleType(), nullable=False),
        StructField("capital_alloc_usd", DoubleType(), nullable=False),   # co-TVaR
        StructField("covar_usd", DoubleType(), nullable=False),
        StructField("pure_premium_rate", DoubleType(), nullable=False),   # $/MW-yr
        StructField("risk_load_rate", DoubleType(), nullable=False),      # $/MW-yr
        StructField("technical_rate", DoubleType(), nullable=False),      # $/MW-yr
        # analytical marginals (∂AAL/∂·)
        StructField("d_aal_d_frequency", DoubleType(), nullable=False),
        StructField("d_aal_d_capacity", DoubleType(), nullable=False),
        StructField("d_aal_d_lmp", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

SUMMARY_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("value", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "asset_rate": ASSET_RATE_SCHEMA,
    "summary": SUMMARY_SCHEMA,
}
