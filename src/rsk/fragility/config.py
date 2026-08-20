"""Fragility / vulnerability configuration (L4b).

Maps a per-asset **inherited hazard index** (the normalized ``[0, 1]`` output of
:func:`rsk.assets.registry.inherit_hazard`) to asset-level impact:

- ``outage_probability`` — a lognormal fragility CDF over the index.
- ``derate_fraction`` — a piecewise-linear capacity derate in ``[0, 1]``.
- ``flow_reduction`` — a piecewise-linear throughput reduction in ``[0, 1]``
  (gas / pipeline assets).

Curves are resolved per asset by specificity on
``(hazard, asset_type, asset_subtype, voltage_class)`` with wildcard fallback,
so a coarse default always applies and specific assets can be tuned. All knobs
load from ``configs/fragility/*.yaml`` or fall back to the defaults here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

MODEL_VERSION = "0.1.0"

WILDCARD = "*"


class FragilityCurve(BaseModel):
    """Lognormal fragility: ``P(outage) = Phi(ln(index / median) / beta)``."""

    median: float = Field(0.6, gt=0.0, description="Index where P(outage)=0.5.")
    beta: float = Field(0.4, gt=0.0, description="Lognormal dispersion (log-std).")


class PiecewiseCurve(BaseModel):
    """Monotonic piecewise-linear map from hazard index to a ``[0, 1]`` response."""

    breakpoints: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0.0, 0.0), (1.0, 1.0)],
        description="(index, response) points, sorted ascending by index.",
    )

    @model_validator(mode="after")
    def _sorted_nonempty(self) -> PiecewiseCurve:
        if len(self.breakpoints) < 2:
            raise ValueError("piecewise curve needs >= 2 breakpoints")
        xs = [x for x, _ in self.breakpoints]
        if xs != sorted(xs):
            raise ValueError("breakpoints must be sorted ascending by index")
        return self

    @property
    def xs(self) -> list[float]:
        """Ascending index breakpoints (the interpolation x-values)."""
        return [x for x, _ in self.breakpoints]

    @property
    def ys(self) -> list[float]:
        """Response values at each breakpoint (the interpolation y-values)."""
        return [y for _, y in self.breakpoints]


class ImpactFunctions(BaseModel):
    """The full curve set applied to one resolved asset class."""

    fragility: FragilityCurve = Field(default_factory=FragilityCurve)
    derate: PiecewiseCurve = Field(
        default_factory=lambda: PiecewiseCurve(
            breakpoints=[(0.0, 0.0), (0.5, 0.0), (1.0, 0.6)],
        )
    )
    flow: PiecewiseCurve = Field(
        default_factory=lambda: PiecewiseCurve(
            breakpoints=[(0.0, 0.0), (0.5, 0.0), (1.0, 0.5)],
        )
    )


def _default_overrides() -> dict[str, ImpactFunctions]:
    """A small seed library; everything else falls back to the global default.

    Keys are ``"hazard|asset_type|asset_subtype|voltage_class"`` with ``*`` as
    a wildcard token at any position.
    """
    return {
        # Wind: EHV/HV transmission lines are the canonical fragile element.
        "wind|transmission|overhead_line|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.5, beta=0.35),
            derate=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.4, 0.0), (1.0, 0.7)]),
        ),
        "wind|generation|*|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.7, beta=0.4),
            derate=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.6, 0.0), (1.0, 0.5)]),
        ),
        # Ice loading hits lines hard at lower index.
        "ice|transmission|overhead_line|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.45, beta=0.35),
        ),
        # --- Flood -------------------------------------------------------
        # Flood vulnerability is governed by ELEVATION RELATIVE TO GRADE, not
        # by how exposed the asset is to weather. That inverts the usual
        # ordering: overhead lines — the most wind/ice fragile asset class —
        # are the most flood-RESISTANT, because the conductors are metres in
        # the air. Only an extreme index (foundation scour / structure
        # washout) takes a line out.
        "flood|transmission|overhead_line|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.88, beta=0.45),
            derate=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.8, 0.0), (1.0, 0.25)]),
        ),
        # Substations are the canonical flood casualty: grade-level
        # transformers, switchgear and control houses, plus below-grade
        # cable vaults. Wet equipment is de-energized immediately.
        "flood|transmission|substation|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.40, beta=0.35),
            derate=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.3, 0.0), (1.0, 0.9)]),
        ),
        # Thermal generation is sited on rivers/coast for cooling water, so
        # the fleet is structurally flood-exposed.
        "flood|generation|*|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.50, beta=0.40),
            derate=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.4, 0.0), (1.0, 0.8)]),
        ),
        # Ground-mounted battery enclosures and pad inverters sit at grade.
        "flood|der|bess|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.42, beta=0.35),
            derate=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.3, 0.0), (1.0, 0.9)]),
        ),
        "flood|lng|lng_terminal|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.50, beta=0.40),
            flow=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.4, 0.0), (1.0, 0.8)]),
        ),
        # Buried pipe is protected from inundation itself; the real failure
        # modes are scour at water crossings and buoyancy uplift, so it is much
        # less fragile than surface plant but not immune.
        "flood|transmission|pipeline_segment|*": ImpactFunctions(
            fragility=FragilityCurve(median=0.75, beta=0.45),
            flow=PiecewiseCurve(breakpoints=[(0.0, 0.0), (0.6, 0.0), (1.0, 0.5)]),
        ),
    }


class FragilityConfig(BaseModel):
    """Root config: a default curve set plus a keyed override library."""

    default: ImpactFunctions = Field(default_factory=ImpactFunctions)
    overrides: dict[str, ImpactFunctions] = Field(default_factory=_default_overrides)
    model_version: str = Field(MODEL_VERSION)

    def resolve(
        self,
        hazard: str,
        asset_type: str | None,
        asset_subtype: str | None,
        voltage_class: str | None,
    ) -> ImpactFunctions:
        """Return the most specific matching curve set, else the default.

        Tries, in order of decreasing specificity: exact key, then each of
        subtype / voltage_class / asset_type replaced by ``*``.
        """
        at = asset_type or WILDCARD
        st = asset_subtype or WILDCARD
        vc = voltage_class or WILDCARD
        candidates = [
            f"{hazard}|{at}|{st}|{vc}",
            f"{hazard}|{at}|{st}|{WILDCARD}",
            f"{hazard}|{at}|{WILDCARD}|{vc}",
            f"{hazard}|{at}|{WILDCARD}|{WILDCARD}",
            f"{hazard}|{WILDCARD}|{WILDCARD}|{WILDCARD}",
        ]
        for key in candidates:
            if key in self.overrides:
                return self.overrides[key]
        return self.default
