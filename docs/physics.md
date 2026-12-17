# Physics — Model 2 Fire Spread Estimation

**OWNER: B.**

This document describes the physical foundations cited in Model 2. The model is a
**simplified, physics-informed cellular automaton** — it is **not** a full
Navier–Stokes / CFD solve, not a Rothermel implementation, and not a certified
operational forecast. All equations below are cited for context and pedagogical
justification only; none are solved explicitly in the prototype.

## 1. Effective Rate of Spread (ROS)

The core propagation formula used by the cellular automaton:

    ROS = ROS_base × F_fuel × F_wind × F_slope × F_moisture

| Factor | Meaning | Bounds | Source |
|--------|---------|--------|--------|
| ROS_base | Base rate of spread (m/min) | — | `configs/simulation.yaml` |
| F_fuel | Fuel combustibility (0 = non-fuel) | [0.0, 1.5] | `configs/simulation.yaml` |
| F_wind | Wind alignment boost/reduction | [0.5, 6.0] | `configs/simulation.yaml` |
| F_slope | Slope effect (uphill faster) | [0.5, 4.0] | `configs/simulation.yaml` |
| F_moisture | Humidity suppression (1.0 = dry, 0.0 = saturated) | [0.0, 1.0] | `configs/simulation.yaml` |

All factors are **bounded** per `configs/simulation.yaml` and are documented but
**not calibrated** on historical fire progression data. The formula is a
pedagogical approximation inspired by fire-behaviour factors, not a Rothermel
model implementation.

## 2. Heat Transfer — Fourier Equation

Heat diffusion through the fuel bed is represented (conceptually) by the Fourier
heat equation:

    ∂T/∂t = α ∇²T

where:
- `T` = temperature (K)
- `t` = time (s)
- `α` = thermal diffusivity (m²/s)
- `∇²` = Laplacian operator

**Status:** Cited only. Not solved in the prototype. The cellular automaton's
ROS-based ignition criterion is a discrete, coarse approximation of heat
diffusion from a burning cell to its neighbours.

## 3. Smoke Transport — Advection-Diffusion Equation

Smoke and hot gases are transported by the wind and spread by turbulent
diffusion, described by the advection-diffusion equation:

    ∂C/∂t + u · ∇C = D_eff ∇²C

where:
- `C` = smoke concentration (kg/m³)
- `u` = wind velocity vector (m/s)
- `D_eff` = effective diffusion coefficient (m²/s)
- `t` = time (s)

**Status:** Cited only. Not solved in the prototype. Wind direction in the
cellular automaton is derived from this concept (wind pushes the fire front
downwind), but no explicit smoke concentration field is computed.

## 4. Fluid Viscosity — Newton's Law

The relationship between shear stress and velocity gradient in a fluid (air) is
given by Newton's law of viscosity:

    τ = μ · (∂u/∂y)

where:
- `τ` = shear stress (Pa)
- `μ` = dynamic viscosity (Pa·s)
- `∂u/∂y` = velocity gradient (s⁻¹)

**Status:** Cited only as context for explaining why wind behaves as a fluid that
can push a fire front. Not used in any computation.

## 5. Prandtl Number

The Prandtl number compares momentum diffusion to thermal diffusion:

    Pr = ν / α

where:
- `ν` = kinematic viscosity of air (m²/s)
- `α` = thermal diffusivity of air (m²/s)

For air at typical fire conditions, Pr ≈ 0.7, meaning momentum diffuses
slightly faster than heat.

**Status:** Cited only as a dimensionless indicator for discussion. Not computed
as a model output — the necessary parameters (ν, α for the specific fuel/air
conditions) are not available in the prototype.

## 6. Navier–Stokes Equations

The general foundation of fluid dynamics (air movement, turbulence, convection
columns) is the Navier–Stokes equations:

    ρ (∂u/∂t + u · ∇u) = −∇p + μ ∇²u + ρ g
    ∇ · u = 0

where:
- `ρ` = air density (kg/m³)
- `u` = velocity vector (m/s)
- `p` = pressure (Pa)
- `μ` = dynamic viscosity (Pa·s)
- `g` = gravitational acceleration (m/s²)

**Status:** Cited only as the general physical foundation of atmospheric fluid
dynamics. **Not solved** in the prototype — no CFD (computational fluid dynamics)
is performed. The cellular automaton is a drastic simplification that captures
wind direction and slope effects at a coarse grid scale without resolving
turbulence, convection columns, or fire whirls.

## 7. What the Model Does NOT Do

| Not done | Reason |
|----------|--------|
| Full Navier–Stokes / CFD solve | Too computationally expensive for a local prototype; not the intended scope |
| Rothermel fire behaviour model | Requires fuel load, fuel bed depth, surface-area-to-volume ratio — not available |
| Crown fire, spotting (embers), firebreak dynamics | Not representable in a simple 2D cellular automaton |
| Human intervention (firefighters, fire trucks) | Outside model scope |
| Rapid wind changes / gusts | Weather is coarse (~9 km ERA5-Land), held constant during a simulation run |
| Certified operational forecast | Model is not calibrated; results are scenarios, not predictions |

## 8. Summary

Model 2 uses a bounded, ROS-based cellular automaton to estimate which cells
could burn over +1 h, +3 h, and +6 h horizons. The physics cited here (Fourier
heat diffusion, advection-diffusion smoke transport, Newton viscosity, Prandtl
number, Navier–Stokes) provide the conceptual justification but are **not
solved**. The prototype deliberately stays at a simplified, physics-informed
level — transparent about its limitations, never presenting unvalidated metrics
or probabilities as operational forecasts.
