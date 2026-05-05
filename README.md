# pinpis-calibrate

`pinpis-calibrate` calculates **variant-site-aware empirical p-values** for gene-level `dN/dS` or `πN/πS` estimates using precomputed neutral simulations.

The main question it answers is:

> Given an observed gene-level `dN/dS` or `πN/πS` estimate, is this value unusually high or unusually low compared with neutral simulations that have a similar number of variant sites?

This avoids interpreting sparse and noisy estimates with fixed thresholds such as `dN/dS > 1`.

---

## Current status

This package is currently in early development.

The bundled null model is a **pre-release neutral null model** intended for development and testing. Some bins currently have limited simulation support, so results should be interpreted cautiously until the final null model is released.

You can inspect the bundled null model with:

```bash
pinpis info
