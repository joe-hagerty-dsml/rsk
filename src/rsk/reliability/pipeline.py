"""Reliability pipeline: network consequence → unserved-energy cost (VOLL)."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

import pandas as pd

from rsk.reliability import kernels
from rsk.reliability.config import ReliabilityConfig
from rsk.reliability.schemas import DAILY_SCHEMA, SUMMARY_SCHEMA
from rsk.schemas import stamp_envelope

logger = logging.getLogger(__name__)


@dataclass
class ReliabilityResult:
    daily: pd.DataFrame
    summary: pd.DataFrame
    values: dict


def _cols(schema) -> list[str]:
    return [f.name for f in schema.fields]


class ReliabilityPipeline:
    """Cost the load-/throughput-not-served from network consequence at VOLL."""

    name = "reliability"

    def __init__(self, config: ReliabilityConfig | None = None) -> None:
        self.config = config or ReliabilityConfig()
        self.model_version = self.config.model_version

    def run(self, consequence: pd.DataFrame) -> ReliabilityResult:
        """Compute daily + summary unserved-energy cost from a consequence frame."""
        cfg = self.config
        if consequence.empty or "load_not_served_mw" not in consequence:
            return self._empty()

        df = consequence.copy()
        lns = df["load_not_served_mw"]
        df["unserved_mwh"] = kernels.unserved_energy_mwh(lns, cfg.hours_per_day)
        df["cost_usd"] = kernels.reliability_cost(df["unserved_mwh"], cfg.voll_usd_mwh)
        run_id = uuid.uuid4().hex

        keep = ["date", "hazard", "load_not_served_mw", "unserved_mwh", "cost_usd"]
        for c in keep:
            if c not in df:
                df[c] = None
        daily = stamp_envelope(
            df[keep],
            source="reliability",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(DAILY_SCHEMA)]

        values = {
            "total_unserved_mwh": float(df["unserved_mwh"].sum()),
            "reliability_cost_usd": float(df["cost_usd"].sum()),
            "mean_daily_lns_mw": float(lns.mean()),
            "worst_day_lns_mw": float(lns.max()),
        }
        summary = stamp_envelope(
            pd.DataFrame({"metric": list(values), "value": list(values.values())}),
            source="reliability",
            model_version=self.model_version,
            config=cfg,
            run_id=run_id,
        )[_cols(SUMMARY_SCHEMA)]

        logger.info(
            "reliability: %.0f MWh unserved, cost $%.0f",
            values["total_unserved_mwh"],
            values["reliability_cost_usd"],
        )
        return ReliabilityResult(daily=daily, summary=summary, values=values)

    def _empty(self) -> ReliabilityResult:
        return ReliabilityResult(
            daily=pd.DataFrame(columns=_cols(DAILY_SCHEMA)),
            summary=pd.DataFrame(columns=_cols(SUMMARY_SCHEMA)),
            values={},
        )
