# IMU-Based Fault Detection using Spectral Clustering (MATLAB)

Unsupervised fault detection from IMU (accelerometer + gyroscope) data. The data was recorded at 20 Hz under several conditions: normal operation, earthquake-like shaking, hitting the arm, hitting the platform, a nearby magnet and extra weight.

## Pipeline (`math_project.m`)
1. **Load and clean:** reads `datasets/all_combined_NO_MAG_VALUES.csv`, fills missing values and removes infinities.
2. **Signals:** acceleration magnitude, gyroscope magnitude and jerk. These are smoothed (moving mean) and z-score normalized.
3. **Unified fault signature:** an energy-weighted combination of the three signals.
4. **Windowed features:** 128-sample windows with 50% overlap, 12 features per window. Time-domain: std, RMS, energy, jerk RMS, kurtosis, IQR, MAD, zero crossings, entropy. Frequency-domain: dominant frequency, spectral energy, spectral entropy.
5. **PCA:** dimensionality reduction, then z-score-based outlier removal.
6. **Spectral clustering:** groups windows into operating and fault conditions.
7. **Visualization:** fault signature, FFT spectrum, PCA feature space, 3D clusters, similarity matrix, cluster evolution and distribution, silhouette plot, and extra principal-component views.
8. **Output:** `optimized_fault_detection_results.csv` (features + cluster label for each window).

## Data
- `datasets/` holds the raw IMU recordings, one CSV per condition, plus the combined files.
- `Pre processed dataset/` holds the preprocessed version of each recording.
- Two files are zipped because they exceed GitHub's 100 MB limit. Unzip them in the same folder if you need them:
  - `datasets/all_combined.zip` → `all_combined.csv`
  - `Pre processed dataset/IMU_Acc_Gyro_20Hz -processed.zip` → `IMU_Acc_Gyro_20Hz -processed.csv`

## Run
Open MATLAB in this folder and run `math_project.m`. It loads the dataset from `datasets/` automatically.

Requires the Statistics and Machine Learning Toolbox (`pca`, `spectralcluster`, `silhouette`, `kurtosis`, `iqr`, `mad`).

Course: 23MAT226, Mathematics for Intelligent Systems 4.
