"""File-count and timestamp checks: what each release holds against what its documentation says.

They read file names, row counts and timestamps only; no signal is analysed. Each prints the
measured value next to the documented one.

    python -m checks.polymer_release DIR          # three polymer entries
    python -m checks.femto_bearing1_4 DIR [DIR2]  # FEMTO Bearing1_4, one or two public copies
    python -m checks.ims_filecount DIR            # IMS third test, file count and span
"""
