# XGBoost Robustness to Missing and Incorrect Data

ECS 171 – Machine Learning | UC Davis | Fall 2026

Group 16: Hayley Prince (Team Leader), Leo Le, Yanwen Zhang

## About the Project

Our project investigates how well XGBoost performs when trained on missing or incorrect data compared to other common machine learning models.

Our assigned research paper, *XGBoost: A Scalable Tree Boosting System* by Chen and Guestrin (2016), introduces a method for handling missing values without requiring imputation. While the paper demonstrates the computational advantages of this approach, we wanted to investigate whether it also improves predictive performance when working with corrupted data.

We compare four machine learning models:

- XGBoost
- Random Forest
- Logistic Regression
- Neural Network (MLP)

We also evaluate XGBoost with explicit imputation to determine whether its native missing-value handling contributes to its robustness.

## Datasets

We use two datasets from the UCI Machine Learning Repository with different feature characteristics and degrees of class imbalance.

| Dataset | Observations | Selected Features | Prediction Target |
|---|---:|---:|---|
| Adult Income | 48,842 | 12 | Income greater than $50,000 |
| AI4I Predictive Maintenance | 10,000 | 6 | Machine failure |

- [Adult Income](https://archive.ics.uci.edu/dataset/2/adult): Contains numerical and categorical features, naturally occurring missing values, and moderate class imbalance.
- [AI4I Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset): Contains machine operating measurements, no naturally occurring missing values, and severe class imbalance.

Both datasets are loaded directly through `ucimlrepo`, so no manual downloads are necessary.

## Experimental Setup

We use shared data preparation and corruption functions across all four models to ensure a consistent comparison.

Each dataset is divided into stratified training (60%), validation (20%), and testing (20%) partitions. We retain the same dataset partitions across all experiments and use three experimental seeds: 42, 43, and 44.

We investigate the following types of corruption:

| Corruption Type | Description |
|---|---|
| MCAR | Randomly removes observed feature values |
| MNAR | Removes values based on their magnitude |
| Measurement Noise | Introduces Gaussian noise into numerical features |
| Label Noise | Randomly flips classification labels |

Models are trained on the original data and on corrupted data at rates of 10%, 20%, 30%, and 40%. For our main experiments, we corrupt the training and validation data while leaving the test set unchanged.

We also conducted a supplementary MCAR experiment in which missing values were introduced into the test set. However, our primary analysis and conclusions focused on experiments with unchanged test data to isolate the effects of training-data corruption and maintain consistency across corruption mechanisms.

Hyperparameters are selected using randomized search with five-fold stratified cross-validation and average precision as the scoring metric. Classification thresholds are selected using validation F1.

We use average precision as our primary evaluation metric due to the class imbalance present in both datasets. We also evaluate accuracy, precision, recall, specificity, F1, macro F1, ROC-AUC, and Matthews Correlation Coefficient (MCC).

## Repository Structure

```text
ECS-171-Project/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── corrupt.py
│   └── compare.py
├── project-notebooks/
│   ├── eda.ipynb
│   ├── XGBoost.ipynb
│   ├── RandomFoerst.ipynb
│   ├── LogisticRegression.ipynb
│   ├── NeuralNetwork.ipynb
│   └── ModelComparisons.ipynb
├── models/
├── results/
├── demo/
├── .gitignore
└── README.md
```

- `src/config.py`: Experiment settings, random seeds, corruption rates, and hyperparameter search settings.
- `src/data.py`: Data loading, cleaning, feature selection, preprocessing, and dataset splitting.
- `src/corrupt.py`: Functions for introducing missing values, measurement noise, and label noise.
- `src/compare.py`: Model evaluation, result aggregation, and comparison figures.
- `project-notebooks/`: Exploratory data analysis, model development, hyperparameter tuning, and experiments.
- `models/`: Saved models, fitted preprocessors, and classification thresholds.
- `results/`: Experimental results, metrics, and visualizations.
- `demo/`: Flask web application for demonstrating model inference.

## Installation

Clone the repository:

```bash
git clone https://github.com/lucky-ee/ECS-171-Project.git
cd ECS-171-Project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install -r demo/requirements-demo.txt
python -m pip install scipy matplotlib seaborn ucimlrepo jupyter ipykernel
```

The main libraries used in this project are NumPy, Pandas, Scikit-learn, XGBoost, Matplotlib, Seaborn, SciPy, Joblib, and Flask.

## Reproducing Our Results

Launch Jupyter Notebook from the root directory:

```bash
jupyter notebook
```

Run the notebooks in `project-notebooks/` in the following order:

1. `eda.ipynb`
2. `XGBoost.ipynb`
3. `RandomFoerst.ipynb`
4. `LogisticRegression.ipynb`
5. `NeuralNetwork.ipynb`
6. `ModelComparisons.ipynb`

Each model notebook contains its preprocessing, hyperparameter search, baseline training, corruption experiments, and evaluation.

The full experiments may take a while to run, particularly the hyperparameter searches and repeated training runs. An internet connection is required to retrieve the datasets.

We have included our saved models and experimental results in the repository, so retraining is not necessary to view the existing results or use the web demo.

To regenerate the model comparison figures using our saved results and baseline models, run the following from the root directory:

```bash
python -m src.compare
```

This step also retrieves the datasets for saved-model evaluation.

## Results

### Model Robustness

![Model Robustness](results/comparison_ap.png)

### Baseline Performance

![Baseline Performance](results/metrics_by_model.png)

### Main Findings

- XGBoost achieved the strongest overall baseline performance on both datasets.
- XGBoost maintained the highest average precision across the main corruption experiments on Adult Income.
- Random Forest was competitive with XGBoost on AI4I, particularly under missing values and measurement noise.
- XGBoost's native missing-value handling did not consistently outperform explicit imputation.
- Label noise had the largest overall impact on model performance.
- Accuracy alone was not sufficient to evaluate performance, particularly on AI4I due to its severe class imbalance.

Our findings suggest that while XGBoost is a strong model for tabular data, its robustness depends on the dataset and the type of corruption introduced.

Additional results, including ROC curves, precision-recall curves, confusion matrices, and inference-time missingness comparisons, can be found in `results/`.

## Web Demo and Model Inference

Our web demo uses trained XGBoost models to predict machine failure on the AI4I dataset.

The user can enter machine operating conditions, select different training corruption rates, compare native missing-value handling against imputation, and visualize the path taken through individual decision trees.

Predictions are generated using saved models, fitted preprocessing pipelines, and classification thresholds. No retraining occurs during inference.

To launch the demo, run the following from the root directory:

```bash
python demo/app.py
```

Open http://127.0.0.1:5000 in your browser.

The demo runs locally using the saved model artifacts and does not require an internet connection once the dependencies are installed.

Backend tests can be run using:

```bash
cd demo
python -m unittest -v test_demo.py
```

## Contributors

- Hayley Prince (Team Leader)
- Leo Le
- Yanwen Zhang

## References

Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.

https://doi.org/10.1145/2939672.2939785

Datasets provided by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/).
