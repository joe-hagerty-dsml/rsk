"""Register ``capital.*`` tables in the schema registry on import."""

from __future__ import annotations

from hazard_platform.schemas._registry import register

from rsk.capital.schemas import TABLE_SCHEMAS

for _name, _schema in TABLE_SCHEMAS.items():
    register("capital", _name, _schema)
