# Welding Sequence Anomaly Detection

<p align="center">
  <img src="Images/welding.png" alt="Industrial Welding Machine" width="100%"><br>
</p>

This repository contains code for my university project on unsupervised anomaly detection in industrial multivariate time series data.

The dataset is provided by **Salzgitter Flachstahl GmbH** and consists of measurements from a welding machine, recorded over 14 days (one Parquet file per day). Each file contains 63 signals sampled at 1 kHz, which yields time series with a total of $1.8 \cdot 10^9$ time points.

> [!NOTE]
> The dataset is not part of this repository because of GitHub size limits and confidentiality.


## Repository Structure

```
.
├── main.py                        # Hydra entry point
├── requirements.txt
├── README.md
├── config/
│   └── config.yaml
│
├── models/                        # ConvAE + baselines
│
├── optimization/                  # Tune hyper-parameters with optuna 
│   ├── prepare_optuna.py
│   └── run_optuna.py
|
├── src/
│   ├── constants.py
│   ├── evaluation.py         
│   ├── helpers.py
│   ├── metrics.py                 
│   ├── model_wrapper.py          
│   ├── plotting.py
|   |
│   ├── data/
│   │   ├── prepare.py
│   │   ├── build_dataset.py
│   │   └── augment.py
|   |
│   ├── resample/
│   │   ├── resamplers.py
│   │   └── resamplers_wrapper.py
|   |
│   └── utils/
│       ├── __init__.py
│       ├── evaluation_utility.py
│       ├── metric_utility.py
│       └── torch_utility.py
|
├── notebooks/                     # Reproducibility
├── assets/                        # Genrated plots
|── Images/
├── data_raw/                      # Data (gitignored)
├── cache/                         # resampled data (gitignored)
└──outputs/                        # scores, metrics, optuna/study.db (gitignored)
```

## Model

My approach was to implement a 1D convolutional autoencoder (ConvAE) inspired by:
> Markus Thill, Wolfgang Konen, Hao Wang, Thomas Bäck. [Temporal convolutional autoencoder for unsupervised anomaly detection in time series](https://www.sciencedirect.com/science/article/pii/S1568494621006724). Applied Soft Computing 112 (2021), 107751.

An overview of the model architecture is shown below:

![ConvAE](Images/ConvAE.png)

## Baselines 

| Method | Description |
|---|---|
| **PCA** | Projects data onto a lower-dimensional hyperplane, with significant deviations from this plane indicating potential outliers. |
| **KNN** | Assigns anomaly scores based on the distance of an instance to its k-th nearest neighbour. |
| **LOF** | Calculates anomaly scores by comparing local density with that of neighbouring instances. |
| **Isolation Forest** | Constructs binary trees in which shorter path lengths from the root indicate a higher likelihood of an anomaly. |
| **LSTM Autoencoder** | Uses Long Short-Term Memory (LSTM) networks to model temporal dependencies and detect anomalies through reconstruction errors. |

## Preprocessing

Before implementation in order to have a lower computation cost, preprocessing was applied on each time series:
- **Sequence extraction**: Consecutive time intervals during which the signal is active are grouped into individual welding sequences, resulting in 383 sequences.
- **Standardisation**: Each feature is standardised, and constant features are removed.
- **Feature selection**: Features that do not describe the welding process itself (e.g. material properties and setpoints) are excluded manually, leaving 25 features.
- **Resampling**: Each sequence is divided into `N = 400` equal time bins, and the maximum of each bin is kept (`bin_max`).

## Performance Evaluation Metrics 

Since the dataset has no labels, synthetic anomalies were injected into 10 % of the sequences, each recieves one of six fault types (spike, dropout, level shift, drift, stuck, noise) in 5 randomly chosen features; see `src/data/augment.py`.

With true positives (TP), false positives (FP) and false negatives (FN), the metrics are defined as:

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad
\text{Recall} = \frac{TP}{TP + FN}
$$

To evaluate ranking performance independently of a decision threshold, **PR-AUC** (main metric), **ROC-AUC** and **Precision@K** with K = 20 are reported.

## Experimental Environment and Training Details

Both ConvAE and LSTMAE are implemented in PyTorch 2.7.1 with ROCm 6.3 and were trained on an AMD Radeon RX 6600.GPU. AdamW is used as the main optimiser, with gradient clipping for stability and early stopping after 10 epochs on validation set. Each experiment is repeated for 5 seeds and the results are averaged over them. The complete list of initial hyper-parameters for ConvAE can be found in `config/config.yaml`, feel free to check it.


## Detection Strategy

### Loss Functions

The mean squared error (MSE) is one of the most commonly used loss functions for anomaly detection. However, it can be strongly influenced by anomalous observations in the training data due to its quadratic penalty.  Therefore, I also investigated the mean absolute error (MAE), the root mean squared error (RMSE) and the Huber loss.

The Huber loss is given by:

$$
l_\delta(\hat{y}, y) =
\begin{cases}
\frac{1}{2}(y-\hat{y})^2, & |y-\hat{y}| \leq \delta \\
\delta\left(|y-\hat{y}|-\frac{\delta}{2}\right), & \text{otherwise}
\end{cases}
$$

The histograms below show the reconstruction error per sequence, pooled over 10 augmentation seeds. The y-axis shows the percentage of sequences within each class, and the x-axis is logarithmically scaled because of the skewed nature of the errors:


![Reconstruction error by training loss](assets/error_hist_ConvAE.png)

With every loss, synthetic anomalies have a higher median error, but the distributions overlap. Since the errors are on different scales, the losses are compared by their detection performance:

![Detection performance by training loss](assets/loss_metrics_ConvAE.png)

MSE, RMSE and Huber perform almost identically, while MAE is slightly weaker in PR-AUC. MSE was therefore kept as the training loss.

### Scoring Functions

The pointwise errors are averaged over all features and time stpes, which yields one anomaly score $s_i$ per sequence. The scores are then converted to robust z-scores:

$$
z_i = \frac{s_i - \text{median}(s)}{1.4826 \cdot \text{MAD}(s)}
$$

A sequence is flagged as anomalous if $z_i \geq 3$. The median and the MAD are used instead of the mean and standard deviation because they are less affected by the anomalies themselves.

## Experimental Environment and Training Details

Both the ConvAE and the LSTM Autoencoder are implemented in PyTorch 2.7.1 with ROCm 6.3 and were trained on an AMD Radeon RX 6600 GPU. The models are optimized with AdamW with MSE loss 

## Training and Validation Curves

![Curves](assets/curves.png)