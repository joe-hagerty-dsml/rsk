"""StructTypes for ``loss.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from rsk.schemas import RSK_METADATA_FIELDS

ASSET_LOSS_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("asset_type", StringType(), nullable=True),
        StructField("capacity_mw", DoubleType(), nullable=True),
        StructField("expected_frequency", DoubleType(), nullable=False),  # events/yr
        StructField("aal_usd", DoubleType(), nullable=False),             # avg annual loss
        StructField("std_annual_loss_usd", DoubleType(), nullable=False),
        StructField("p99_annual_loss_usd", DoubleType(), nullable=False),
        StructField("max_annual_loss_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

PORTFOLIO_LOSS_SCHEMA = StructType(
    [
        StructField("sim_id", LongType(), nullable=False),
        StructField("annual_loss_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "asset_loss": ASSET_LOSS_SCHEMA,
    "portfolio_loss": PORTFOLIO_LOSS_SCHEMA,
}
