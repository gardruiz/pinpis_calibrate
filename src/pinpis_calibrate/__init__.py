"""
pinpis-calibrate.

Variant-site-aware empirical p-values for gene-level dN/dS or piN/piS
using precomputed neutral simulations.
"""

from pinpis_calibrate.api import add_pvalues, load_null_model, pvalue

__all__ = ["pvalue", "add_pvalues", "load_null_model"]
