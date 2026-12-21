# UAV image restoration baselines

![tests](https://github.com/deissgonnon/uav-image-restoration-baselines/actions/workflows/tests.yml/badge.svg)

Classical (non-deep-learning) baselines for restoring drone images degraded by **fog**, **low light** and **sensor noise**, with a reproducible PSNR/SSIM benchmark.

Learned restoration models such as my [DEP-RNet](https://github.com/deissgonnon/three-restore) should be compared against simple, well-understood methods. This repository provides those baselines, the synthetic degradations used to test them, and a benchmark script that runs in about 15 seconds on a laptop CPU.

![Fog example](results/example_fog.png)

## What is in here

**Degradations** (`restore/degrade.py`)
- **Fog**: the atmospheric scattering model `I = J·t + A·(1 − t)`, with transmission `t = exp(−β·depth)`. Depth grows toward the top of the frame, as in an oblique drone view. The true transmission map is returned too, so dehazing methods can be checked against it.
- **Low light**: darkened exposure (gamma 2.2, gain 0.45) plus signal-dependent shot noise and read noise, like a real camera sensor.
- **Noise**: additive Gaussian noise with σ = 25/255, a standard denoising benchmark level.

**Methods** (`restore/methods.py`), written with OpenCV and NumPy
- **Dark channel prior** dehazing (He, Sun & Tang, CVPR 2009), with the transmission map refined by a **guided filter** implemented from scratch
- **CLAHE** (contrast-limited adaptive histogram equalization) on the lightness channel
- **Auto gamma** and **multi-scale Retinex** for low light
- **Gaussian**, **bilateral** and **non-local means** denoising

## Results

Mean over the 4 colour sample images bundled with scikit-image (coffee, cat, rocket, motorcycle), resized to at most 512 px. Times are per image on a laptop CPU. The best PSNR per degradation is in bold.

**Fog**

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |
|---|---|---|---|
| (degraded input) | 9.27 | 0.605 | - |
| CLAHE | 10.50 | 0.722 | 30 |
| **Dark channel prior** | **19.38** | **0.900** | 18 |
| DCP + CLAHE | 17.25 | 0.771 | 20 |

**Low light + sensor noise**

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |
|---|---|---|---|
| (degraded input) | 9.71 | 0.183 | - |
| Auto gamma | 18.17 | 0.355 | 5 |
| CLAHE | 12.23 | 0.382 | 4 |
| Retinex (MSR) | 9.87 | 0.256 | 411 |
| **Auto gamma + NL-means** | **18.69** | **0.474** | 372 |

**Gaussian noise (σ = 25)**

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |
|---|---|---|---|
| (degraded input) | 20.47 | 0.327 | - |
| Gaussian blur | 27.95 | 0.705 | 1 |
| **Bilateral** | **28.72** | 0.717 | 11 |
| NL-means | 27.22 | **0.757** | 353 |

### What the numbers say

- **Dark channel prior** removes most of the fog (+10 dB). On the coffee image its estimated transmission is close to the true one (mean absolute error 0.03), apart from bright white objects, which the prior mistakes for haze.
- Adding **CLAHE after dehazing** looks punchier but lowers both scores: it changes contrast away from the true image.
- In low light, **brightening alone amplifies the sensor noise**. Denoising after brightening gives the best SSIM (0.47 vs 0.36). There is still a large gap to close, which is where learned models help.
- For noise, **bilateral** gets the best PSNR, while **non-local means** keeps more structure (best SSIM) at about 30× the cost.

![Low light example](results/example_low_light.png)
![Dark channel prior transmission](results/dcp_transmission.png)
![Noise example](results/example_noise.png)

## Run it

```bash
pip install -r requirements.txt
python benchmark.py                          # scikit-image sample images
python benchmark.py --images path/to/frames  # your own clean images, e.g. VisDrone frames
pytest                                       # 8 tests
```

Outputs: `results/benchmark.csv` (every image × method), `results/benchmark.md` (summary) and the example figures.

## Limitations

- The degradations are synthetic. Real fog is not uniform, and real night images also have blur, glare and colour casts.
- The denoising strengths are set for σ = 25. Other noise levels need other settings.
- PSNR and SSIM measure closeness to the clean image, not whether an object detector still finds small objects. Measuring detection is what DEP-RNet adds.

## References

- K. He, J. Sun, X. Tang. *Single Image Haze Removal Using Dark Channel Prior.* CVPR 2009.
- K. He, J. Sun, X. Tang. *Guided Image Filtering.* ECCV 2010.
- A. Buades, B. Coll, J.-M. Morel. *A Non-Local Algorithm for Image Denoising.* CVPR 2005.
- D. J. Jobson, Z. Rahman, G. A. Woodell. *A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes.* IEEE TIP 1997.

## License

MIT
