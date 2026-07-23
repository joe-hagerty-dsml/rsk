"""StructType definitions for the ``assets.*`` tables.

Two tables form the registry substrate:

- ``assets.asset_registry`` — one row per physical asset, entity-keyed by
  ``asset_id`` (source-prefixed for stability, e.g. ``hifld:sub:12345``).
- ``assets.asset_h3_xref`` — many-to-many asset<->cell mapping with the share
  (``weight``) of each asset that falls in each cell. A flat table (never an
  array column) so every downstream join stays a plain pandas/Spark join.

Both reuse the canonical metadata envelope columns shared platform-wide.
"""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

#: Canonical metadata envelope appended to every asset table (a subset of the
#: foundation envelope — the forecast/ensemble fields do not apply to assets).
ASSET_METADATA_FIELDS: list[StructField] = [
    StructField("canonical_crs", StringType(), nullable=False),
    StructField("source", StringType(), nullable=False),
    StructField("quality_flag", StringType(), nullable=False),
    StructField("model_version", StringType(), nullable=False),
    StructField("config_version", StringType(), nullable=False),
    StructField("run_id", StringType(), nullable=False),
    StructField("processing_timestamp", TimestampType(), nullable=False),
]

ASSET_REGISTRY_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("domain", StringType(), nullable=False),          # power | gas
        StructField("asset_type", StringType(), nullable=False),
        StructField("asset_subtype", StringType(), nullable=True),
        StructField("geometry_type", StringType(), nullable=False),   # point|line|polygon
        StructField("geometry_wkt", StringType(), nullable=False),    # EPSG:4326 WKT
        StructField("centroid_lat", DoubleType(), nullable=False),
        StructField("centroid_lon", DoubleType(), nullable=False),
        StructField("voltage_kv", DoubleType(), nullable=True),
        StructField("pressure_class_psig", DoubleType(), nullable=True),
        StructField("capacity_mw", DoubleType(), nullable=True),
        StructField("capacity_mmcfd", DoubleType(), nullable=True),
        StructField("fuel_type", StringType(), nullable=True),
        StructField("operator", StringType(), nullable=True),
        StructField("voltage_class", StringType(), nullable=True),    # EHV|HV|MV|LV
        StructField("attributes_json", StringType(), nullable=True),
    ]
    + ASSET_METADATA_FIELDS
)

ASSET_H3_XREF_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("h3_index_res9", StringType(), nullable=False),
        StructField("weight", DoubleType(), nullable=False),
        StructField("h3_res7", StringType(), nullable=True),
        StructField("h3_res8", StringType(), nullable=True),
    ]
    + ASSET_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "asset_registry": ASSET_REGISTRY_SCHEMA,
    "asset_h3_xref": ASSET_H3_XREF_SCHEMA,
}
