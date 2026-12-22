# Recovering a tapered sinusoid in noisy measurements

**Bayesian parameter estimation · Metropolis–Hastings · 2,000 samples**

A sinusoid grows rapidly, then fades near time 4. How precisely can we locate the turn-off? This reanalysis of the [group presentation](archive/Presentation.pdf) fits the original [time series](data/gw_data.csv) and checks what remains after subtracting the model.

![Measurements, fitted waveform and residuals](results/fit.png)

## What the chain estimates

| Parameter | Median | Central 68% interval |
|---|---:|---:|
| α · amplitude scale | 1.399 | 1.354–1.444 |
| β · envelope transition | 3.935 | 3.912–3.959 |
| γ · angular frequency | 10.0014 | 9.9949–10.0075 |

[Posterior quantiles and effective sample sizes](results/posterior.csv) follow the same row order. The model is

$$h(t)=\alpha e^t [1-\tanh(2(t-\beta))]\sin(\gamma t).$$

Uniform priors cover (0, 2), (1, 10) and (1, 20) respectively. Bounded least squares starting at (1, 2, 10) initializes a local Gaussian random walk. The proposal uses the inverse curvature approximation scaled by 2.38²/3. The likelihood fixes a common noise scale at the residual RMS with three fitted degrees of freedom removed (23.94). The historical script used 20% of the overall sample standard deviation.

**Interpretation.** The changing residual spread challenges the constant-variance assumption. Intervals are conditional on this approximation and the sampled mode. The CSV supplies no detector metadata or calibrated strain units. This is a waveform estimation exercise and cannot establish an astrophysical detection.

![Post-warmup chains and marginal densities](results/diagnostics.png)

With seed 42, the sampler accepts 32.3% of 30,000 proposals. It discards the first quarter and estimates effective sample size by summing autocorrelations until the first nonpositive lag. Inspect multiple seeds before inferring convergence. The local file `results/chain.npz` retains every step.

To repeat with another seed, run `python run.py --steps 60000 --seed 7`. For another CSV use `--input path.csv` with one header row, increasing time in the first column and amplitude in the last.

The [archive](archive/) credits Sameer Choudhary, Arpit and Naman Verma and keeps the presentation source alongside its original figures.

## Reproduce the figure and tables

From the repository root on Python 3.12, run the following in a POSIX shell. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
```

The default run writes to [results](results/) without opening a display. Matching output files are replaced. Run `python run.py --help` for options. The [original materials](archive/) are preserved for comparison and may require historical dependencies or paths.
