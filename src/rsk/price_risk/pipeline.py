"""Price-risk pipeline: generation revenue-at-risk from LMP volatility."""

from __future__ import annotations

import logging
import uuid

import numpy as np
import pandas as pd

from rsk.price_risk import kernels
from rsk.price_risk.config import PriceRiskConfig
from rsk.price_risk.schemas import ASSET_REVENUE_RISK_SCHEMA
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class PriceRiskPipeline:
    """Per-generation-asset revenue distribution + revenue-at-risk from LMP scenarios."""

    name = "price_risk"

    def __init__(self, config: PriceRiskConfig | None = None) -> None:
        self.config = config or PriceRiskConfig()
        self.model_version = self.config.model_version

    def run(self, registry: pd.DataFrame) -> pd.DataFrame:
        """Compute revenue-at-risk for each generation asset (systematic LMP risk)."""
        cfg = self.config
        gen = (
            registry[registry.get("asset_type") == "generation"]
            if "asset_type" in registry
            else registry.iloc[0:0]
        )
        gen = (
            gen[pd.to_numeric(gen.get("capacity_mw"), errors="coerce").notna()]
            if "capacity_mw" in gen
            else gen.iloc[0:0]
        )
        if gen.empty:
            return pd.DataFrame(columns=_cols(ASSET_REVENUE_RISK_SCHEMA))

        rng = np.random.default_rng(cfg.seed)
        lmp = kernels.simulate_lmp(
            cfg.lmp_mean_usd_mwh,
            cfg.lmp_log_sigma,
            cfg.n_sims,
            rng,
        )
        rows = []
        for _, a in gen.iterrows():
            cap = float(a["capacity_mw"])
            rev = kernels.annual_revenue(cap, cfg.capacity_factor, cfg.hours_per_year, lmp)
            exp, down, rar = kernels.revenue_at_risk(rev, cfg.downside_alpha)
            rows.append(
                {
                    "asset_id": a["asset_id"],
                    "capacity_mw": cap,
                    "expected_revenue_usd": exp,
                    "downside_revenue_usd": down,
                    "revenue_at_risk_usd": rar,
                }
            )

        out = stamp_envelope(
            pd.DataFrame(rows),
            source="price_risk",
            model_version=self.model_version,
            config=cfg,
            run_id=uuid.uuid4().hex,
        )[_cols(ASSET_REVENUE_RISK_SCHEMA)]
        logger.info(
            "price_risk: %d gen assets, total revenue-at-risk $%.0f",
            len(out),
            float(out["revenue_at_risk_usd"].sum()),
        )
        return out
