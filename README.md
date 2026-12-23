# Predictive Maintenance Prototype (AI4I 2020 Dataset) — AWS SageMaker
 
**Dataset:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (CC BY 4.0)  
**DOI:** `10.24432/C5HS5C`  

---

## 1. Project Overview

This project implements an end-to-end cloud machine learning prototype on **AWS SageMaker AI** to predict industrial equipment failures (`Machine failure` binary target) using sensor readings from the AI4I 2020 dataset.

The workflow covers:
- Reproducible data exploration, integrity verification (SHA-256), and leakage-free preprocessing.
- Handling severe class imbalance via **train-only random oversampling (50/50)**.
- Managed cloud training of **XGBoost** models on AWS SageMaker with a controlled hyperparameter experiment (`max_depth`: `5` vs. `3`).
- Packaging the selected model artifact (`model.tar.gz`) with metadata and preprocessing rules.
- Real-time cloud deployment (**no retraining**) and standalone client validation (`client.py`).
- Full held-out test evaluation, endpoint recreation proof, and complete resource cleanup.

---

## 2. Dataset & Reproducibility

- **Source File:** `ai4i2020.csv` (10,000 rows, 14 columns)
- **SHA-256 Checksum:** `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
- **Target Variable:** `Machine failure` (`0` = No Failure, `1` = Failure)
- **Excluded Columns (Identifiers & Leakage Prevention):**
  - `UDI`, `Product ID` (row/product identifiers)
  - `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (failure mode flags that leak the target label)
- **Features Used (6):**
  1. `Type` (categorical: `L` → `0`, `M` → `1`, `H` → `2`)
  2. `Air temperature [K]`
  3. `Process temperature [K]`
  4. `Rotational speed [rpm]`
  5. `Torque [Nm]`
  6. `Tool wear [min]`

### Data Splitting & Class Imbalance Solution
1. **Stratified Split:** `70%` Train / `15%` Validation / `15%` Test (`random_state=42`).
2. **Post-Split Encoding:** `Type` is encoded strictly after splitting using `artifacts/preprocessing.json`.
3. **Class Balancing:** Random oversampling (`sklearn.utils.resample`) is applied **strictly to the training set only** to achieve a 50/50 balance. The validation and held-out test sets remain untouched to preserve real-world imbalance during evaluation.

---

## 3. Infrastructure & Environment

- **Cloud Platform:** AWS SageMaker AI
- **Training Instance:** `ml.m4.xlarge` (managed SageMaker XGBoost container `xgboost:1.7-1`)
- **Deployment Instance:** `ml.t2.medium` (small CPU real-time endpoint)
- **S3 Bucket:** `<your-s3-bucket>` *(replaced with placeholder for public repository security)*
- **Key Library Note:** Local evaluation required downgrading `xgboost` in the notebook kernel from `3.1+` to `1.7.6` (or `2.1.4`) to maintain binary format compatibility with the SageMaker `xgboost:1.7-1` training container.

---

## 4. Model Training & Validation Findings

Both XGBoost models were trained on AWS SageMaker using the balanced `train.csv` with `scale_pos_weight=1` (avoiding double-weighting of class `1`). A single controlled change was tested by reducing `max_depth` from **`5`** (`v1`) to **`3`** (`v2`).

### Validation Set Comparison (Untouched Imbalanced Split)

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-score (Class 1) | Runtime (sec) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class Baseline** | `0.9660` | `0.0000` | `0.0000` | `0.0000` | `0.0` |
| **XGBoost v1 (`max_depth=5`, thr=0.5)** | **`0.9813`** | **`0.7091`** | `0.7647` | **`0.7358`** | `221.6` |
| **XGBoost v2 (`max_depth=3`, thr=0.5)** | `0.9540` | `0.4151` | **`0.8627`** | `0.5605` | `221.7` |

### Selected Model Justification
**XGBoost v1 (`max_depth=5`)** was selected as the final model because it achieved the highest validation F1-score (`0.7358` vs. `0.5605` for v2 and `0.0000` for the baseline) and far stronger precision (`0.7091` vs. `0.4151`) with nearly identical training runtime (`221.6s` vs. `221.7s`). While v2 improved recall to `0.8627`, it did so at the cost of excessive false positives that dropped overall accuracy below the majority-class baseline (`0.9540` vs. `0.9660`).

---

## 5. Deployment, Client Validation & Held-Out Test Evaluation

- **Deployment Method:** Deployed directly from the saved `model.tar.gz` artifact in S3 using SageMaker `Model()` (**no retraining**).
- **Standalone Client (`client.py`):** Validates raw inputs before invoking the endpoint (missing fields, unsupported `Type`, non-numeric values, and non-finite `NaN`/`Inf` values), encodes features using `artifacts/preprocessing.json`, and returns `predicted_class`, raw `model_score`, `threshold_used`, `model_version`, and `latency_ms`.
- **Client Validation Suite:** Tested **6 valid held-out cases** (3 non-failures, 3 failures) and **4 invalid cases** (all rejected client-side prior to calling AWS).
- **Held-Out Test Evaluation:**
  - All `1,500` held-out test feature rows (without labels) were scored via the live SageMaker endpoint and saved to `prepared_data/deployed_predictions.csv`.
  - Summary metrics are saved in `artifacts/test_metrics_summary.csv` and visualized in `plots/plot4_confusion_matrix.png`.
  - *Note: Model scores are raw XGBoost logistic outputs and have not been validated as calibrated probabilities.*

### Held-Out Test Metrics (Placeholder — Update from `artifacts/test_metrics_summary.csv`)

| Metric | Value |
| :--- | :---: |
| **TN / FP / FN / TP** | `1430 / 19 / 13 / 38` |
| **Accuracy** | `0.9787` |
| **Precision (Class 1)** | `0.6667` |
| **Recall (Class 1)** | `0.7451` |
| **F1-score (Class 1)** | `0.7037` |

---

## 6. Recreation Proof & Resource Cleanup

1. The original endpoint (`it7207-ai4i-v1-endpoint`) and its configuration were deleted via `boto3` (`sagemaker` client).
2. A fresh endpoint (`it7207-ai4i-recreated-v1`) was recreated strictly from the saved `model.tar.gz` artifact in S3 (**no retraining**) and verified with a live test prediction.
3. The recreated endpoint and endpoint configuration were permanently deleted, and zero `InService` endpoints remained in the AWS Console prior to closing the lab.

---

## 7. Repository Structure

```text
.
├── it7207_capstone.ipynb           # End-to-end SageMaker workflow notebook
├── client.py                       # Standalone inference client with input validation
├── ai4i2020.csv                    # Raw dataset (AI4I 2020, CC BY 4.0)
├── artifacts/
│   ├── checksum.txt                # SHA-256 hash of ai4i2020.csv
│   ├── preprocessing.json          # Fixed encoding, feature order, balancing config
│   ├── model_metadata.json         # Selected model version, hyperparameters, runtime
│   ├── requirements.txt            # Pinned Python package versions
│   ├── model.tar.gz                # Packaged winning model artifact (XGBoost v1)
│   ├── validation_comparison.csv   # Baseline vs. v1 vs. v2 validation metrics
│   ├── six_valid_cases.csv         # Valid endpoint client test results
│   ├── four_invalid_cases.csv      # Invalid client-side rejection test results
│   ├── consistency_check.csv       # Endpoint vs. local saved model comparison
│   ├── final_test_evaluation.csv   # Deployed model vs. baseline on test set
│   └── test_metrics_summary.csv    # Final test confusion matrix & class 1 metrics
├── plots/
│   ├── plot1_class_distribution.png
│   ├── plot2_torque_vs_speed.png
│   ├── plot3_model_comparison.png
│   └── plot4_confusion_matrix.png
├── prepared_data/
│   ├── train.csv                   # Balanced training split (no header/index)
│   ├── validation.csv              # Original validation split (no header/index)
│   ├── test_features.csv           # Held-out test features only (no labels)
│   ├── test_labels_and_raw.csv     # Raw test inputs + row_index + labels
│   └── deployed_predictions.csv    # Live endpoint predictions for all 1,500 test rows
└── README.md
```

---

## 8. How to Run Locally / Reproduce

1. **Install dependencies:**
   ```bash
   pip install -r artifacts/requirements.txt
   ```
   *(Ensure `xgboost==1.7.6` or `2.1.4` is installed if loading the binary `xgboost-model` artifact locally.)*
2. **Run the notebook:**
   Open `it7207_capstone.ipynb` in AWS SageMaker JupyterLab, replace `<your-s3-bucket>` with your approved S3 bucket name, and run Cells 1–10 in order.
3. **Use the standalone client:**
   ```python
   from client import WorkshopFailureClient

   client = WorkshopFailureClient(
       endpoint_name="<your-endpoint-name>",
       region_name="<your-aws-region>"
   )
   result = client.predict({
       "Type": "M",
       "Air temperature [K]": 298.1,
       "Process temperature [K]": 308.6,
       "Rotational speed [rpm]": 1551,
       "Torque [Nm]": 42.8,
       "Tool wear [min]": 0
   })
   print(result)
   ```

---
## 9. Limitations

* **Synthetic Dataset:** AI4I 2020 models synthetic milling machine behavior; real-world deployment would require validation on actual plant telemetry and ongoing drift monitoring.
* **Uncalibrated Scores:** The raw XGBoost logistic output is evaluated against a fixed `0.5` threshold and has not been validated as a calibrated probability.
* **Single Controlled Tuning Step:** Only `max_depth` (`5` vs. `3`) was varied in this project; further tuning of learning rate, regularization, or the decision threshold could improve precision/recall trade-offs.

## 10. Acknowledge code you adapted
* **AWS SageMaker Python SDK & Boto3 Patterns:** Training, deployment (`Model.deploy`), and real-time inference invocation (`sagemaker-runtime.invoke_endpoint`) follow standard patterns from the official [Amazon SageMaker Python SDK](https://sagemaker.readthedocs.io/) and [AWS Boto3 documentation](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html) for the managed `sagemaker-xgboost:1.7-1` container.
* **Preprocessing, Balancing & Evaluation:** Stratified splitting (`train_test_split`), random oversampling (`resample`), baseline modeling (`DummyClassifier`), and evaluation metrics/plotting (`confusion_matrix`, `ConfusionMatrixDisplay`, `f1_score`) use standard workflows from the [scikit-learn documentation](https://scikit-learn.org/stable/).
* **XGBoost Scoring:** Local model loading and consistency checks (`xgb.Booster`, `xgb.DMatrix`) follow the official [XGBoost Python API documentation](https://xgboost.readthedocs.io/).

**Note:** Generative AI has been used to improve the code used in this project and for debugging preposes. 
