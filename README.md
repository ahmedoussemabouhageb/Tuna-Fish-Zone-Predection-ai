Tuna Fishing Hotspot Prediction  North Tunisia

A deep learning project for predicting tuna fishing hotspots in the waters off North Tunisia using ocean environmental data and historical fishing activity. The model ensemble combines ConvLSTM, a Convolutional Autoencoder, and a Vision Transformer to forecast where fishing vessels are most likely to concentrate during peak tuna season.


Overview

Tuna fishing activity in the Mediterranean is highly seasonal and spatially concentrated. This project learns to predict the most likely fishing hotspots by correlating historical vessel activity with environmental ocean conditions such as sea temperature, salinity, currents, and chlorophyll concentration. Rather than predicting exact fishing hours, the model ranks spatial cells by likelihood of activity, making it useful for planning and resource allocation.

The pipeline covers vessel data ingestion, ocean feature extraction, hotspot identification, model training across three architectures, and ensemble evaluation with test-time augmentation.


Study Area


Region: North Tunisia coastal waters
Latitude: approximately 38.0°N to 38.75°N
Longitude: approximately 8.0°E to 9.5°E
Peak season: May, June, and July (months with historically significant tuna catch)
Spatial resolution: 0.25° grid



Data Sources

Vessel Activity (Global Fishing Watch)


Daily fishing effort records from 2019 to 2024
Columns used: latitude, longitude, date, fishing hours, vessel hours, vessel count (MMSI), and gear type
Gear types weighted by fishing intensity: tuna purse seines weighted highest, drifting longlines as baseline


Ocean Environmental Data (Copernicus Marine Service)


Sea surface currents (U and V components)
Sea water temperature
Salinity
Chlorophyll-a concentration
Sea surface height (SSH / zos)
Mixed layer depth (MLD)
Bathymetry (static, log-transformed)


All ocean data is filtered to peak months only and interpolated to a common spatial grid.


Hotspot Detection

Before training, fishing hotspot cells are identified from the historical record:


Grid cells with cumulative fishing hours above a threshold (1286 hours for North Tunisia) are labelled hotspots.
A small number of low-activity noise cells near hotspots are kept to help the model learn spatial boundaries.
A historical prior is computed per cell as a normalised fishing score, used during training as a regularisation signal to prevent the model from predicting activity in areas with no historical record.
A season curve based on monthly catch totals is used to weight training samples by time of year.



Model Architectures

Three independent models are trained and later combined into an ensemble.

ConvLSTM (sequence model)

Processes a 14-day input sequence of ocean state maps through three stacked ConvLSTM cells. A temporal attention mechanism re-weights hidden states across the sequence before decoding. The decoder produces a spatial fishing intensity map with land masking applied. Best suited for capturing how environmental conditions evolve over time before the prediction date.

Overcomplete Convolutional Autoencoder (frame model)

Takes only the most recent ocean state frame as input and passes it through a deep encoder-decoder with batch normalisation and dropout. The overcomplete design (128-channel bottleneck for a small spatial domain) encourages the model to learn rich spatial feature representations. Fastest to train and best at capturing snapshot spatial patterns.

Vision Transformer (frame model)

Divides the spatial domain into patches and processes them through a Transformer encoder with multi-head self-attention. Patch embeddings are decoded back to pixel space and refined with convolutional heads. Captures long-range spatial dependencies that local convolutions may miss, such as correlations between distant ocean features.

All three models use a Softplus activation on the output to keep predictions strictly positive and apply a land mask to zero out predictions over land cells.


Loss Function

A custom composite loss is used for all models, combining four terms:


Weighted MSE: standard reconstruction loss with higher penalty on false positives (predicting activity where there is none) and class imbalance correction.
Rank loss: penalises the model when the top predicted cells do not overlap with the top true fishing cells, encouraging correct spatial ranking over absolute values.
Top-1 margin loss: explicitly pushes the prediction at the true top-1 hotspot cell above the mean of all other cells by a fixed margin.
Entropy regularisation: penalises over-concentrated predictions where one cell dominates the output distribution, encouraging spatial diversity.


A historical prior regularisation term is also applied during training with a weight that decays linearly from 0.6 to 0.4 over the training epochs, nudging the model toward historically active areas early in training.


Training Setup


Input sequence length: 14 days
Train years: 2019, 2020, 2021, 2022, 2023
Validation and test years: 2024 (stratified by month)
Batch size: 8
Optimiser: AdamW with weight decay 1e-3 and betas (0.9, 0.95)
Scheduler: Cosine annealing with warm restarts every 20 epochs
Epochs: 80 maximum with early stopping (patience 25)
Gradient clipping: max norm 1.0
Augmentation: random horizontal flip and Gaussian noise on training sequences


Weighted random sampling is used during training to up-sample sequences with high fishing intensity, recent years (which are weighted more heavily to reflect data quality trends), and spatially concentrated fishing events.

A collapse detection mechanism monitors how many unique Top-1 cells the model predicts across validation samples. If the model collapses to always predicting the same cell for three consecutive epochs, early stopping patience increments.


Ensemble and Evaluation

At inference time, the three model outputs are combined using a rank-based ensemble:


Each model's spatial prediction is converted to per-cell ranks within hotspot cells.
Ranks are normalised to 0-1 and averaged with weights: ConvLSTM 2%, Autoencoder 58%, Vision Transformer 40%.
Predictions outside hotspot cells or with no historical prior signal are zeroed out.
Test-time augmentation (5 passes with small Gaussian noise) is applied and averaged.


Evaluation metrics (computed only over hotspot cells):


Top-1, Top-3, Top-5 overlap accuracy: percentage of test sequences where the predicted top-k cells match the true top-k fishing cells.
All metrics are compared against a persistence baseline (predicting tomorrow equals today) to measure genuine model skill.
RMSE and Pearson correlation over all sea cells.
Skill score: percentage improvement in RMSE over the persistence baseline.
Unique Top-1 diversity: how many distinct cells the model identifies as top-1 across all test sequences (a measure of spatial diversity vs. collapse).



Project Structure

.
├── tuna-prediction-complete.ipynb   Full training and evaluation notebook
├── best-convlstm-north.pt           Best ConvLSTM checkpoint
├── best-ae-north.pt                 Best Autoencoder checkpoint
├── best-vit-north.pt                Best Vision Transformer checkpoint


Requirements


Python 3.9 or later
PyTorch
xarray
netCDF4
h5netcdf
scipy
numpy
pandas
matplotlib



Author

Oussema Bouhajeb
