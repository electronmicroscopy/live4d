"""Direct ptychography with the optimum bright-field (OBF) weighting, a live channel next to
parallax.

`core` is the method: the correlation route of quantem's `DirectPtychographyMontage`, ported to
torch on the parallax geometry (`DirectPtychoSetup`: the probe, the canvas layout and the Gram;
`reconstruct_once`: a whole `latest` store in one call). It imports no Holoscan; the parallax
lifecycle (`live4d.parallax.direct_ptycho`) steps it inside the operator callbacks.
"""

from live4d.algorithms.direct_ptycho.core import DirectPtychoSetup, reconstruct_once

__all__ = ["DirectPtychoSetup", "reconstruct_once"]
