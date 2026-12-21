Mean over 4 images. Best method per degradation in bold.

### Fog

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |
|---|---|---|---|
| (degraded input) | 9.27 | 0.605 | - |
| CLAHE | 10.50 | 0.722 | 30 |
| **Dark channel prior** | 19.38 | 0.900 | 18 |
| DCP + CLAHE | 17.25 | 0.771 | 20 |

### Low light + sensor noise

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |
|---|---|---|---|
| (degraded input) | 9.71 | 0.183 | - |
| Auto gamma | 18.17 | 0.355 | 5 |
| CLAHE | 12.23 | 0.382 | 4 |
| Retinex (MSR) | 9.87 | 0.256 | 411 |
| **Auto gamma + NL-means** | 18.69 | 0.474 | 372 |

### Gaussian noise (σ=25)

| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |
|---|---|---|---|
| (degraded input) | 20.47 | 0.327 | - |
| Gaussian blur | 27.95 | 0.705 | 1 |
| **Bilateral** | 28.72 | 0.717 | 11 |
| NL-means | 27.22 | 0.757 | 353 |
