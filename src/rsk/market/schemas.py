"""StructType for the ``market.economic_exposure`` table.

One row per ``(asset_id, date, hazard)``: the dollar-risk and reliability
exposure derived from asset impact valued at the locational marginal price.
"""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from rsk.fragility.schemas import IMPACT_METADATA_FIELDS

ECONOMIC_EXPOSURE_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("date", DateType(), nullable=False),
        StructField("hazard", StringType(), nullable=False),
        StructField("capacity_mw", DoubleType(), nullable=True),
        StructField("outage_probability", DoubleType(), nullable=True),
        StructField("derate_fraction", DoubleType(), nullable=True),
        StructField("energy_at_risk_mwh", DoubleType(), nullable=False),
        StructField("lmp_usd_mwh", DoubleType(), nullable=False),
        StructField("dollar_risk", DoubleType(), nullable=False),
        StructField("reliability_score", DoubleType(), nullable=False),
    ]
    + IMPACT_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "economic_exposure": ECONOMIC_EXPOSURE_SCHEMA,
}
