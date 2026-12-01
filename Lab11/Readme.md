# ARTI 402 — Deep Learning · Lab 11: Generative Models (VAEs and GANs)

This lab turns the Lab 9 autoencoder into a generative model. A variational autoencoder (VAE) makes the latent space a distribution, so new digits can be created by decoding random codes. The lab then trains a small generative adversarial network (GAN), where a generator and a discriminator compete. Everything is written in NumPy with hand-written backpropagation, as in Lab 5.

## Files

| File | Description |
|---|---|
| `arti402_Lab11_2240005261.ipynb` | Completed lab notebook with all outputs visible |
| `arti402_figures.py` | Helper file that draws the lab diagrams (provided with the course, not modified) |

## Dataset

- **VAE part:** the scikit-learn `load_digits` dataset (the same 8 × 8 digits as Lab 9), scaled to 0–1 and split 75 / 25 with stratification (`random_state=0`): 1,347 training images and 450 test images.
- **GAN part:** no dataset file. The "real" data is a single number drawn from a normal distribution N(3, 0.5).

## What was implemented

| Part | Function / Code | Idea |
|---|---|---|
| Exercise 1 | `reparameterize` | `z = mu + sigma * eps`, with `eps` drawn outside the network so gradients can flow |
| Exercise 2 | `kl_divergence` | Closed-form KL divergence between N(mu, sigma²) and N(0, 1) |
| Exercise 3 | `vae_loss` | Binary cross-entropy reconstruction plus beta times KL |
| Exercise 4 | gradient check | Hand-written VAE backward pass checked against central differences (with `eps` held fixed) |
| Exercise 5 | generating digits | Random codes from N(0, 1) decoded by the plain AE (beta = 0) and by the VAE (beta = 1) |
| Exercise 6 | `generation_score` | A logistic regression "judge" trained on real digits scores how convincing the generated images are |
| Exercise 7 | latent walk | A straight-line path between the codes of a 0 and an 8, decoded step by step |
| Exercise 8 | 1-D GAN | Discriminator and generator gradients: `(D(real) - 1) / n`, `(D(fake) - 0) / n`, and `(D(fake) - 1) / n` for the generator |
| Checkpoint 1 | written answers | Why `mu` and `logvar`, the reparameterization trick, why KL also punishes over-confidence |
| Assessment Q1–Q2 | beta table and breaking point | Effect of beta on reconstruction, KL, code spread and generation quality |

## Results

**Reparameterization and KL checks:**
- A dimension with variance 1 gives samples with std 0.983.
- A dimension with variance 0.0001 stays at its mean (5.000, std 0.010).
- KL is 0 for a standard normal, 6.000 when the mean is shifted to 2, and 5.423 when the variance is too small (0.01).

**Gradient check:** the worst relative error across all 10 parameter arrays is 1.98e-06.

**Generation judge:** the judge reaches 0.969 accuracy on real test digits, with a mean confidence of 0.903.

**Effect of beta (Q1, 8-number code, 400 epochs):**

| beta | Reconstruction | KL | Code std | Judge confidence |
|---|---|---|---|---|
| 0.0 (plain AE) | 17.24 | 86.33 | 2.46 | 0.495 |
| 1.0 (VAE) | 20.90 | 3.49 | 0.67 | 0.676 |
| 4.0 | 27.21 | 0.00 | 0.01 | 0.300 |

**Finding the breaking point (Q2):**

| beta | Reconstruction | KL | Code std | Judge confidence |
|---|---|---|---|---|
| 1.0 | 20.90 | 3.49 | 0.67 | 0.676 |
| 1.5 | 22.58 | 2.10 | 0.56 | 0.621 |
| 2.0 | 24.34 | 1.16 | 0.44 | 0.543 |
| 3.0 | 27.12 | 0.03 | 0.09 | 0.288 |

The chosen setting is **beta = 1**. It gives the best generations, and the model collapses between beta = 2 and beta = 3.

**Latent walk (0 to 8):** the judge reads the 8 frames as 0, 0, 0, 8, 8, 8, 8, 1. The digits change smoothly, with one wobble at the end.

**1-D GAN (3,000 steps, 4 discriminator steps per generator step):**

| Step | Fake mean | Fake std | D(real) | D(fake) |
|---|---|---|---|---|
| 0 | 1.18 | 1.70 | 0.87 | 0.47 |
| 600 | 2.99 | 0.32 | 0.50 | 0.50 |
| 1200 | 3.02 | 0.42 | 0.49 | 0.50 |
| 1800 | 3.05 | 0.50 | 0.51 | 0.50 |
| 2400 | 2.99 | 0.48 | 0.50 | 0.50 |
| 3000 | 2.98 | 0.52 | 0.51 | 0.50 |

The target is mean 3.00 and std 0.50. In the end the discriminator answers about 0.5 for everything, which means it can no longer tell real numbers from fake ones.

## Key takeaways

- A VAE encoder outputs a distribution (`mu`, `logvar`) instead of a single point, and the KL term pulls all codes towards N(0, 1).
- The reparameterization trick moves the randomness into an input (`eps`), so backpropagation works through the sampling step.
- The plain autoencoder rebuilds best, but the VAE generates best. Good generation needs a tidy latent space, and that costs some reconstruction.
- Too much KL causes posterior collapse: the encoder sends every image to the origin (code std 0.01), and the decoder produces one blurry average digit.
- A GAN does not reconstruct anything. The generator learns only from the discriminator's opinion, and training reaches a balance when the discriminator outputs 0.5.
- GANs are sensitive to settings such as `D_STEPS`, while a VAE has a loss that can be written down and minimised directly.

## How to run

1. Put `arti402_Lab11_2240005261.ipynb` and `arti402_figures.py` in the same folder.
2. Install the requirements: `pip install numpy matplotlib scikit-learn jupyter`
3. Open the notebook and run all cells from top to bottom (Kernel → Restart & Run All). The full run takes about 1–2 minutes on CPU.

## Notes

- This lab uses only NumPy. The VAE backward pass and the Adam optimizer are provided by the lab and checked numerically.
- The digit labels are not used to train the VAE. They are used only by the judge classifier and for choosing the digits in the latent walk.
- Results depend on the fixed random seeds used in the notebook.
