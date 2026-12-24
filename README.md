# Welding Sequence Anomaly Detection

<p align="center">
  <img src="Images/welding.png" alt="Industrial Welding Machine" width="100%"><br>
</p>

This repository contains code for my university project based on unsupervised anomaly detection in industrial multivariate time series data.

The data set is provided by **Salzgitter Flachstahl GmbH** and consists of the measures of the welding machine, recorded over 14 days (one Parquet file per day). Each file contains 63 signals sampled at 1 kHz, which yields time series measured at in total $1.8 \cdot 10^9$ time points.

Note that the dataset was provided by Salzgitter Flachstahl GmbH and is not part of this repository, as it may not be shared.

## Repository Structure

```text
.
├── main.py                            # Entry point
├── config.yaml                        # Configuration
├── data.py                            # Preprocessing
├── model.py                           # ConvAE architecture
├── train.py                           # Training loop
├── util.py                            # Utils
├── plot_manager.py                    # Visualisation
├── requirements.txt
│
├── data/                              # Parquet files (not included)
├── cache/                            
├── models/
│   └── N_*/
│       └── models_latent*/
│           ├── conv_ae_seed*.pt       # Model checkpoints
│           ├── history.json           # Train/val params
│           └── preprocessing.npz      # Standardisation params
├── assets/                            
├── Images/                            # README Images
```

## Model

My approach was to implement a 1D-Convolutional Autoencoder(CAE) inspired by:
> Markus Thill, Wolfgang Konen, Hao Wang, Thomas Bäck. [Temporal convolutional autoencoder for unsupervised anomaly detection in time series](https://www.sciencedirect.com/science/article/pii/S1568494621006724?via%3Dihub). Applied Soft Computing 112 (2021), 107751.

![ConvAE](Images/ConvAE.png)

The idea is to use one encoder and one decoder with two 1D convolutional layers each.

## Preprocessing

Before implementation in order to have a lower computation cost, preprocessing was applied on each time series:
- **Sequence extraction**: Consecutive time intervals during which the `welding ON` signal is active are grouped into individual welding sequences, resulting in 383 sequences.
- **Standardisation**: Each feature is z-score standardised. Constant features are removed.
- **Resampling**: Each sequence is resampled to a fixed number of `N_SAMPLES` using linear interpolation.

Then those sequences are split into training (80\%) and validation (20\%) sets.

## Detection Strategy

Given an input sequence $X \in \mathbb{R}^{F \times N}$ ($F$ features, $N$ time steps) and its reconstruction $\hat{X}$, then the error is measured:

$$
\text{MSE}(X) = \frac{1}{F \cdot N} \sum_{i=1}^{F} \sum_{j=1}^{N} \left(X_{i,j} - \hat{X}_{i,j}\right)^2
$$

To reduce the influence of random weight initialisation, 5 models with different seeds are trained and their errors are averaged:

$$
s(X) = \frac{1}{5} \sum_{k=1}^{5} \text{MSE}_k(X)
$$

Resulting scores are strongly right-skewed. Therefore to reduce skew; calculate robust z-scores on log-transformed errors: 

<details>
<summary>Score Distribution</summary>

![Model Architecture](assets/scores_N600_latent4.png)
</details>

$$
z(X) = \frac{\log s(X) - \mathrm{median}(\log s)}{1.4826 \cdot \mathrm{MAD}(\log s)}
$$

The decision rule is:

$$
\text{anomaly} = z(X) > 3
$$

## Training and Validation Loss

![Curves](assets/curves.png)

I started with `N=300` samples and a `latent=8`. To investigate the effect of the bottleneck, I first reduced the latent dimension to 4 while keeping N unchanged. As expected, the tighter bottleneck increased the reconstruction error (0.21 --> 0.30).

Next, I increased the latent dimension to 16. The MSE dropped to 0.15, but the mean reconstruction error increased (1.2 --> 1.9) and varied strongly across seeds. This suggests that a larger bottleneck allows the model to fit the training data more closely, but also leads to less stable behaviour.

I repeated the experiments with `N=600` and `N=1200` samples. The results showed that, for `latent=4`, the sample size had almost no influence on the training and median validation MSE.

For the final configuration, I chose N=600 and latent=4. The smaller bottleneck forces the model to learn only the dominant patterns, while maintaining stable results. At the same time, `N=600` preserves more temporal detail without affecting computational cost.

> I didn't experiment much with the number of epochs and the batch size because curves already converge within 100 epochs and the dataset is small (307 / 32 $\approx$ 10 batches/epoch), so training is fast and stable.

## Results

![Results](assets/signals_N600_latent4.png)

Most flagged sequences are grouped together and represent changes in operating conditions: the dominant signal is shifted by a constant offset. Only seq 212–214 don't follow this pattern. Here, the z-score increases steadily (3.0 --> 4.3 --> 5.5) which points to a gradual drift that builds up over three consecutive welds rather than a sudden change in settings.

## Further Work

- **Training on cleaned data:** Remove flagged sequences and evaluate models reconstruction quality.

- **Data augmentation:** Experiment with time-series augmentation techniques (scaling, shifting, rotation).

- **Baseline comparison:** Benchmark against other methods (Isolation Forest, PCA, LSTM Autoencoder).

- **Feature engineering:** Include sequence duration as an additional feature.




