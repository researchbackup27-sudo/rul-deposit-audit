"""Deposit-specific extraction: raw public files -> per-unit channel frames -> accumulator.

One module per deposit. Each exposes `load(directory, ...)` returning

    frames         dict unit id -> DataFrame of channels, rows in time order
    lifetimes      dict unit id -> lifetime in the deposit's native unit
    strata         dict unit id -> operating group (sub-dataset, condition or failure mode)
    label_channel  the channel the failure timestamp was read from, or None

and a command line that writes the accumulator the analysis scripts read:

    python -m extraction.polymer DIR --out accumulators/polymer.json
    python -m extraction.cmapss  DIR --variant raw  --out accumulators/cmapss_raw.json
    python -m extraction.cmapss  DIR --variant norm --out accumulators/cmapss_norm.json
    python -m extraction.femto   DIR --out accumulators/femto.json
    python -m extraction.ims     DIR --out accumulators/ims.json

Run them from the repository root. Each also takes `--units FILE` to write the per-unit table
(unit, lifetime, stratum) used by the stratified and grouped resampling scripts.
"""
