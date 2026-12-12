### What is happening

**1. Noise model.** Every pixel of a camera image carries random noise: photon "shot" noise,
which grows with brightness, plus a constant read-out noise. The app estimates both from the
image itself (or uses the gain and read noise you give it) and applies the *generalised
Anscombe transform*, which makes the noise the same size everywhere.

**2. Noise2Void.** A small U-Net was trained on noisy images only. During training random
pixels are hidden and the network must guess them from their neighbours. Noise cannot be
guessed (it is independent from pixel to pixel) but stars, nebulae and galaxies can, so the
network learns to output the signal without the noise. No clean "ground-truth" images are
ever needed, which is why the method suits astronomy, where they do not exist.

**3. Instance segmentation.** Pixels clearly above the sky background are grouped into
sources; touching sources are split by multi-threshold deblending (as in SExtractor), and each
source gets a position, brightness, size and shape.

### Does it help?

The table below comes from simulated skies where the true stars are known. *Completeness* is
the share of real stars found when every method is allowed the same small number of false
detections; *photometry error* is how far faint-star brightness measurements are off.
Lower residual noise alone is not the goal: heavy smoothing lowers noise but blurs stars
(*FWHM ratio* above 1) and steals their light (negative *photometry bias*).
