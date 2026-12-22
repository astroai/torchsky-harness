# Separating sky, nebulae and blended sources

The same extended light can count as signal in a surface-brightness study
and as a nuisance in a stellar catalogue. A smooth output image does not
answer which photons were assigned correctly. Score three different
operations, and record where injections enter the processing chain.

| Operation | Inputs | Measurements |
| --- | --- | --- |
| Instrumental and atmospheric sky | Native calibrated visits with sky present | Repeat error, recovery of fixed and variable diffuse emission, point-source response |
| Foreground separation for a stellar catalogue | Sky-subtracted images containing structure | Residual foreground, stellar throughput and astrometry, missing wings, false compact peaks and recovered nebulosity in the separate output |
| Blended catalogue inference | A common set of calibrated pixels, masks, PSFs and noise models | Detection and pair completeness at fixed false positives, position and flux errors, predictive calibration and close-pair counts |

## DeNeb

Bertin and collaborators describe DeNeb in the
[RCW 36 study, section 2.2](https://arxiv.org/html/2601.08555v1#S2.SS2).
A multiscale convolutional model separates an image into nebular and
source contributions. They applied it to ESO HAWK-I mosaics in J, H and
Ks after conventional sky subtraction. The study identifies ESO
programme 0104.C-0369. Its [artificial-star measurements](https://arxiv.org/html/2601.08555v1#S3.SS4)
inserted sources into images that had already undergone DeNeb processing.
Those measurements test detection in the resulting images. They cannot
quantify the part of an injected star absorbed by the network.

The [Euclid Abell 2390 analysis](https://arxiv.org/html/2507.07629v1#S2.SS3)
used DeNeb to reduce contamination by Galactic cirrus and other extended
features. The authors describe a failure on some large galaxies in
the u band, absent from training. Include out-of-band tests and large
galaxies when evaluating transfer.

As of 13 December 2026 we could verify applications and a high-level
method description. We could not locate a public executable with
weights, a training release or matched WIRCam outputs. The
[AstrOmatic catalogue](https://www.astromatic.net/software/) provides
other packages. [Euclid compact-source stacks](https://arxiv.org/html/2405.13496#S6.SS1)
have their own background processing. Neither constitutes a DeNeb run.
**DeNeb remains unscored.** A matched test needs the release and weights
or a set of outputs made by the authors from both original and
pre-injected inputs. Save both output components, their sum, masks,
units and model version. Include a second round of injections after
processing to separate network losses from downstream selection.

## Dual-phase flow matching

[Duan and Regier](https://arxiv.org/abs/2610.28919) first generate a
configuration of occupied locations, then infer source properties
conditional on that configuration. Their [real-data example](https://arxiv.org/html/2610.28919v1#S2)
uses Rubin DP1 imaging of the Extended Chandra Deep Field South.
[Appendix A](https://arxiv.org/html/2610.28919v1#A1) includes
architecture and pseudocode. We did not verify a public runnable release
or trained weights for this method. **DPFM remains unscored.**

The [Torchsky calibration experiment](calibration.md) asks a narrower question. Can a
detection shortlist discard a viable companion before the joint
measurement step? Compare two installations with the same PSF bank,
catalogue cap, pixel noise, training phases and refinement budgets.
Measure catalogue changes and flux predictions on withheld phases.
An improvement here does not establish the calibration of source counts
or a comparison against posterior samples.

For a future direct comparison, use matched Rubin cutouts with independent
higher-resolution positions, retain unmatched and split objects, and
report the close-pair distribution as a function of separation and
contrast. Compare repeated detections, time and memory at matched
false-positive rates. Evaluate posterior coverage only for methods
that supply the relevant distributions.
