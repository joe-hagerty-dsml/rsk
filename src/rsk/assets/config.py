"""Configuration for the energy-asset registry (L4a).

The asset registry ingests power and gas infrastructure from open data
sources, snaps each feature onto the canonical H3 grid, and lets every
asset inherit the hazard indices of the cells it occupies. All knobs live
here as pydantic models so they can be loaded from ``configs/assets/*.yaml``
or constructed with sane defaults.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

MODEL_VERSION = "0.1.0"

#: The canonical fine-cell column name the whole platform joins on. The name
#: is historical — the cells are at whatever resolution the grid was built at
#: (see ``state_runner._build_canonical_grid``).
CANONICAL_CELL_COL = "h3_index_res9"

#: Equal-area CRS used for length/area weighting of line/polygon assets.
#: NAD83 / Conus Albers — appropriate for the US-wide open asset sources.
DEFAULT_COMPUTATION_CRS = "EPSG:5070"


class VoltageClassBins(BaseModel):
    """Thresholds (kV) mapping a line/substation voltage to a fragility class.

    Classes drive which fragility curve is selected downstream (Phase 2):
    ``EHV`` (extra-high), ``HV`` (high), ``MV`` (medium), ``LV`` (low).
    """

    ehv_min_kv: float = Field(345.0, gt=0, description="EHV at/above this kV.")
    hv_min_kv: float = Field(100.0, gt=0, description="HV at/above this kV.")
    mv_min_kv: float = Field(1.0, gt=0, description="MV at/above this kV.")

    @model_validator(mode="after")
    def _ordered(self) -> VoltageClassBins:
        if not (self.ehv_min_kv > self.hv_min_kv > self.mv_min_kv):
            raise ValueError("voltage bins must satisfy ehv > hv > mv")
        return self

    def classify(self, voltage_kv: float | None) -> str | None:
        """Return the voltage-class label for a voltage in kV (or None)."""
        if voltage_kv is None:
            return None
        if voltage_kv >= self.ehv_min_kv:
            return "EHV"
        if voltage_kv >= self.hv_min_kv:
            return "HV"
        if voltage_kv >= self.mv_min_kv:
            return "MV"
        return "LV"


class SourceFlags(BaseModel):
    """Toggle which open-data sources are ingested.

    Phase 1 ships HIFLD + WRI GPPD (single-file downloads, no API keys). The
    remaining sources are stubbed behind these flags and land in later phases.
    """

    hifld: bool = Field(True, description="HIFLD substations/lines/plants + gas.")
    wri_gppd: bool = Field(True, description="WRI Global Power Plant Database.")
    pudl: bool = Field(False, description="PUDL utility/operator enrichment.")
    eia860: bool = Field(False, description="EIA-860 generators + BESS.")
    phmsa: bool = Field(False, description="PHMSA gas pipelines + LNG.")
    osm: bool = Field(False, description="OpenStreetMap power/pipeline tags.")


class AssetRegistryConfig(BaseModel):
    """Root config for the asset registry pipeline."""

    h3_resolution: int = Field(
        9,
        ge=0,
        le=15,
        description="Resolution assets are snapped to; match the grid's fine res.",
    )
    parent_resolutions: list[int] = Field(
        default_factory=lambda: [7, 8],
        description="Parent H3 resolutions added to the xref for roll-ups.",
    )
    line_densify_m: float = Field(
        250.0,
        gt=0,
        description="Vertex spacing (m) used to densify lines before snapping.",
    )
    computation_crs: str = Field(
        DEFAULT_COMPUTATION_CRS,
        description="Equal-area CRS for line-length / polygon-area weighting.",
    )
    min_weight: float = Field(
        1e-4,
        ge=0.0,
        description="Drop asset/cell pairs whose normalized weight is below this.",
    )
    download_sources: bool = Field(
        False,
        description="Allow readers to fetch missing open data (GPPD, HIFLD) into cache.",
    )
    hifld_services: dict[str, str] | None = Field(
        None,
        description="Override HIFLD ArcGIS FeatureServer URLs per layer if defaults 404.",
    )
    voltage_bins: VoltageClassBins = Field(default_factory=VoltageClassBins)
    sources: SourceFlags = Field(default_factory=SourceFlags)
    model_version: str = Field(MODEL_VERSION)

    @model_validator(mode="after")
    def _parents_below_fine(self) -> AssetRegistryConfig:
        bad = [r for r in self.parent_resolutions if r >= self.h3_resolution]
        if bad:
            raise ValueError(
                f"parent_resolutions {bad} must be coarser than h3_resolution {self.h3_resolution}"
            )
        return self
