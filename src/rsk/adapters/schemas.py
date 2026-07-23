"""StructType for the ``impact.network_consequence`` table.

One row per date: the network-level consequence of a hazard's asset impacts —
load-not-served, line loading, and outage aggregates — produced by a simulator
adapter. Reuses the impact metadata envelope.
"""

from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from rsk.fragility.schemas import IMPACT_METADATA_FIELDS

NETWORK_CONSEQUENCE_SCHEMA = StructType(
    [
        StructField("date", DateType(), nullable=False),
        StructField("hazard", StringType(), nullable=False),
        StructField("domain", StringType(), nullable=False),
        StructField("solver", StringType(), nullable=False),
        StructField("n_outaged", DoubleType(), nullable=True),
        # Power-domain metrics (null for gas).
        StructField("available_capacity_mw", DoubleType(), nullable=True),
        StructField("demand_mw", DoubleType(), nullable=True),
        StructField("load_not_served_mw", DoubleType(), nullable=True),
        StructField("max_line_loading_pct", DoubleType(), nullable=True),
        # Gas-domain metrics (null for power).
        StructField("available_throughput_mmcfd", DoubleType(), nullable=True),
        StructField("demand_mmcfd", DoubleType(), nullable=True),
        StructField("throughput_not_served_mmcfd", DoubleType(), nullable=True),
        StructField("min_pressure_ratio", DoubleType(), nullable=True),
        # Cross-domain service-not-served fraction in [0, 1].
        StructField("service_not_served_fraction", DoubleType(), nullable=True),
        StructField("converged", BooleanType(), nullable=True),
        StructField("network_confidence", DoubleType(), nullable=True),
    ]
    + IMPACT_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "network_consequence": NETWORK_CONSEQUENCE_SCHEMA,
}
