"""Register ``impact.*`` tables in the schema registry on import."""

from __future__ import annotations

from rsk.fragility.schemas import TABLE_SCHEMAS
from hazard_platform.schemas._registry import register

for _name, _schema in TABLE_SCHEMAS.items():
    register("impact", _name, _schema)
