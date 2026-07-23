"""Register ``price_risk.*`` tables in the schema registry on import."""

from __future__ import annotations

from hazard_platform.schemas._registry import register

from rsk.price_risk.schemas import TABLE_SCHEMAS

for _name, _schema in TABLE_SCHEMAS.items():
    register("price_risk", _name, _schema)
