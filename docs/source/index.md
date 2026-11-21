---
myst:
  html_meta:
    "description lang=en": "VibeSpin documentation: a Python framework for simulating and analyzing two-dimensional lattice spin models (Ising, XY and q-state Clock) with Numba-accelerated Monte Carlo, including physics background, benchmarks and API reference."
---

# VibeSpin Documentation Hub

Welcome to the VibeSpin documentation. VibeSpin is a high-performance Python framework for simulating and analyzing two-dimensional lattice spin models, including the foundational **Ising, XY, and Clock models**.

```{note}
**Notebook Source of Truth:** The notebook files located under `docs/source/` are symlinks to the original files in the root `notebooks/` directory. Edits must be made in `notebooks/`, not in `docs/source/`. Do not replace the symlinks with standalone copies.
```

```{toctree}
:maxdepth: 2
:caption: User Guides:

introduction
physics
code
scripts
AGENTS
BIBLIOGRAPHY
changelog
```

```{toctree}
:maxdepth: 1
:caption: Research & Analysis:

benchmarks
wolff_efficiency
dynamic_critical_exponents
ising_relaxation_and_autocorrelation_analysis
ising_temperature_sweep
xy_temperature_sweep
clock_temperature_sweep
bkt_transition
correlation_and_coarsening
```

```{toctree}
:maxdepth: 2
:caption: API Reference:

api/modules
```

## Indices and tables

* {ref}`genindex`
* {ref}`modindex`
* {ref}`search`
