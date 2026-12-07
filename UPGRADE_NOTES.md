# Upgrade notes

- Reworked tempo/phase detection with FFT autocorrelation and half/double-time checks.
- Improved beat-phase scoring against transient energy.
- Reworked track ducking into a fast sidechain-style dip with exponential recovery.
- Improved kick click/noise/tok transient synthesis.
- Added a soft mix safety limiter to reduce harsh peak clipping.

The converter is still signal-processing based; it does not use a trained neural music model.
