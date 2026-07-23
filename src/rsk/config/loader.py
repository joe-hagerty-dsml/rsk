"""Config loaders for rsk (asset registry / fragility / market).

Self-contained YAML loading (no dependency on hzrd's private loader). Each
loader unwraps an optional top-level key and validates into the package's
pydantic model.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def _load_yaml(path: Path | str) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if data is None:
        raise ValueError(f"Configuration file is empty: {path}")
    return data


def load_asset_config(path: Path | str):
    """Load + validate an asset-registry config into ``AssetRegistryConfig``."""
    from rsk.assets.config import AssetRegistryConfig

    data = _load_yaml(path)
    if "assets" in data:
        data = data["assets"]
    return AssetRegistryConfig.model_validate(data)


def load_fragility_config(path: Path | str):
    """Load + validate a fragility config into ``FragilityConfig``."""
    from rsk.fragility.config import FragilityConfig

    data = _load_yaml(path)
    if "fragility" in data:
        data = data["fragility"]
    return FragilityConfig.model_validate(data)


def load_market_config(path: Path | str):
    """Load + validate a market config into ``MarketConfig``."""
    from rsk.market.config import MarketConfig

    data = _load_yaml(path)
    if "market" in data:
        data = data["market"]
    return MarketConfig.model_validate(data)
