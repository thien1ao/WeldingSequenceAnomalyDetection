# Welding Sequence Anomaly Detection

<p align="center">
  <img src="Images/welding.png" alt="Industrial Welding Machine" width="100%"><br>
</p>

This repository contains code for my university project based on unsupervised anomaly detection in industrial multivariate time series data.

The data set is provided by **Salzgitter Flachstahl GmbH** and consists of the measures of the welding machine, recorded over 14 days (one Parquet file per day). Each file contains 63 signals sampled at 1 kHz, which yields time series measured at in total $1.8 \cdot 10^9$ time points.

> Note: Due to GitHub restrictions and as it may not be included, the dataset is not part of this repository.

## Repository Structure

```text
.
├── main.py                            # Entry point
├── requirements.txt
├── config/
│   └── config.yaml                    # Configuration
│
├── models/                            # Anomaly detection algorithms
│
├── src/
│   ├── data/
│   │   ├── dataset.py                 # Loading and caching
│   │   ├── preprocess.py              # Standardization and feature extraction
│   │   └── augment.py                 # Augmentations
|   |
│   ├── resample/                      # Resampling methods
│   ├── utils/     
|   |                                  # Training loop, evaluation and metric utils
│   ├── model_wrapper.py               # Common Interface
│   ├── evaluation.py                  # Experiment pipeline
│   ├── metrics.py                     # Metrics and thresholds
│   ├── helpers.py                     # Grouping and rank helpers
│   └── plotting.py                    # Visualisation
│
├── notebooks/                         # Exploratory analysis and reproducibility
|
├── data_raw/                          # Parquet files (not included)
├── cache/                             # Preprocessed data (generated)
├── outputs/                           # Scores and results (generated)
├── assets/                            # Generated plots 
└── Images/                            # README images
```

## Model

My approach was to implement a 1D-Convolutional Autoencoder(CAE) inspired by:
> Markus Thill, Wolfgang Konen, Hao Wang, Thomas Bäck. [Temporal convolutional autoencoder for unsupervised anomaly detection in time series](https://www.sciencedirect.com/science/article/pii/S1568494621006724?via%3Dihub). Applied Soft Computing 112 (2021), 107751.

An overview of the model architecture is shown below:

![ConvAE](Images/ConvAE.png)

## Preprocessing

Before implementation in order to have a lower computation cost, preprocessing was applied on each time series:
- **Sequence extraction**: Consecutive time intervals during which the signal is active are grouped into individual welding sequences, resulting in 383 sequences.
- **Standardisation**: Each feature is standardised, and constant features are removed.
- **Feature selection**: Features that do not describe the welding process itself (e.g. material properties and setpoints) are excluded manually, leaving 25 features.
- **Resampling**: Each sequence is divided into `N = 400` equal time bins, and the maximum of each bin is kept (`bin_max`).

<span style="color: purple;">The resampling method and `N` were selected based on the average PR-AUC on synthetic anomalies over 5 seeds using baseline algorithms (see Implementation in `models/`).</span>

## Detection Strategy

The mean squared error (MSE) is one of the most commonly used loss functions for anomaly detection. However, it can be strongly influenced by anomalous observations in the training data due to its quadratic penalty.  Therefore, I also investigated the mean absolute error (MAE), the root mean squared error (RMSE) and the Huber loss:

The Huber loss is given by:

$$
l_\delta(\hat{y}, y) =
\begin{cases}
\frac{1}{2}(y-\hat{y})^2, & |y-\hat{y}| \leq \delta \\
\delta\left(|y-\hat{y}|-\frac{\delta}{2}\right), & \text{otherwise}
\end{cases}
$$

The pointwise errors are averaged over all features and time stpes, which yields one anomaly score $s_i$ per sequence. The scores are then converted to robust z-scores:

$$
z_i = \frac{s_i - \text{median}(s)}{1.4826 \cdot \text{MAD}(s)}
$$

A sequence is flagged as anomalous if $z_i \geq 3$. The median and the MAD are used instead of the mean and standard deviation because they are less affected by the anomalies themselves.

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




