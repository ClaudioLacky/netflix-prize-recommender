# Netflix Prize — SVD Recommender System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Recommender%20Systems-blue)

## Project Overview

A collaborative filtering recommender system inspired by the Netflix Prize challenge, based on Singular Value Decomposition (SVD) and low-rank matrix approximation.

The objective is to predict missing user ratings by identifying latent preference patterns in a highly sparse user-item matrix.

The project explores dimensionality reduction, matrix factorization, hyperparameter selection, and statistical evaluation of predictive performance.

## Dataset

The project uses the MovieLens 1M dataset, provided by the GroupLens Research Lab.

| Dataset characteristic | Value |
|---|---:|
| Users | 6,040 |
| Movies | 3,706 |
| Ratings | 1,000,209 |
| Rating scale | 1–5 |
| Matrix density | 4.47% |
| Matrix sparsity | 95.53% |

Dataset: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

## Methodology

The recommendation pipeline consists of:

1. Data preprocessing and ID remapping.
2. User-based training, validation, and test splitting.
3. User-item rating matrix construction.
4. User mean centering and missing value handling.
5. Singular Value Decomposition (SVD).
6. Low-rank matrix reconstruction.
7. Latent factor selection on the validation set.
8. Final evaluation on the independent test set.

### Dataset Splitting

Ratings are randomly partitioned for each user using a fixed random seed to ensure reproducibility.

| Subset | Ratings | Percentage |
|---|---:|---:|
| Training | 797,758 | 79.76% |
| Validation | 97,383 | 9.74% |
| Test | 105,068 | 10.50% |

The training set is used to construct the rating matrix and compute the SVD.

The validation set is used exclusively for latent factor selection, while the test set is reserved for final performance evaluation.

### Matrix Factorization

The centered user-item matrix is decomposed using SVD:

$$
R_c = U \Sigma V^T
$$

A low-rank approximation is obtained by retaining the first k singular components:

$$
\hat{R}_c = U_k \Sigma_k V_k^T
$$

Predicted ratings are reconstructed by restoring user means and clipping the resulting values to the original rating scale of 1–5.

## Hyperparameter Selection

Different numbers of latent factors are evaluated on the validation set to investigate the trade-off between model complexity and predictive accuracy.

| Latent factors (k) | Validation RMSE |
|---:|---:|
| 5 | 0.969568 |
| 10 | 0.959912 |
| **20** | **0.955280** |
| 50 | 0.961282 |
| 100 | 0.974612 |

The best configuration among the evaluated candidates is **k = 20**.

Increasing the number of latent factors beyond this value leads to higher validation errors, suggesting reduced generalization performance.

## Results

The selected model is evaluated on the independent test set.

| Evaluation metric | Value |
|---|---:|
| Optimal latent factors | 20 |
| Validation RMSE | 0.9553 |
| Test RMSE | 0.9608 |
| Test MAE | 0.7607 |
| Mean squared error | 0.9230 |
| Maximum absolute error | 3.7481 |
| 90th percentile absolute error | 1.5524 |
| 95th percentile absolute error | 1.9016 |
| Large errors (>= 3 rating points) | 242 |
| Large error percentage | 0.23% |
| Total test predictions | 105,068 |

The model achieves an average absolute prediction error of approximately 0.76 rating points.

The similar validation and test RMSE values suggest consistent predictive performance across the two held-out subsets.

## Data Visualization

The project generates visualizations for:

- User-item matrix sparsity.
- Validation RMSE across latent dimensions.
- Test prediction error distribution.
- Actual versus predicted ratings.

These visualizations support model selection and statistical analysis of prediction errors.

## Project Structure

```
netflix-prize-recommender/
├── main.py
├── compute_rmse.py
├── reconstruct_k.py
├── split_by_user.py
├── requirements.txt
├── .gitignore
├── README.md
└── netflix_prize_report.pdf
```

| File | Description |
|---|---|
| `main.py` | Main recommendation and evaluation pipeline |
| `compute_rmse.py` | RMSE computation |
| `reconstruct_k.py` | Low-rank matrix reconstruction |
| `split_by_user.py` | User-based dataset partitioning |
| `requirements.txt` | Project dependencies |
| `netflix_prize_report.pdf` | Original academic presentation |

## Installation

Clone the repository:

```bash
git clone https://github.com/ClaudioLacky/netflix-prize-recommender.git
cd netflix-prize-recommender
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the MovieLens 1M dataset from the official website.

Create a `data` directory in the project root and rename the original `ratings.dat` file to `film_ratings.dat`.

The expected dataset path is:

```
data/film_ratings.dat
```

## Usage

Run the main pipeline:

```bash
python main.py
```

The program performs data preprocessing, matrix factorization, hyperparameter selection, final evaluation, and result visualization.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Singular Value Decomposition
- Collaborative Filtering
- Statistical Model Evaluation

## Limitations

- Cold-start problem for unseen users and items.
- Approximation of missing ratings through mean centering.
- Computational cost of full SVD.
- Limited representation of nonlinear preference patterns.
- Static model requiring recomputation when new data is introduced.

## Future Improvements

- Funk SVD and optimization-based matrix factorization.
- Hybrid recommendation approaches.
- Temporal analysis of user preferences.
- Evaluation on additional recommendation datasets.
- Comparison with alternative recommendation models.

## Project Presentation

The original academic presentation is available here:

[Project Presentation (PDF)](netflix_prize_report.pdf)

The implementation has subsequently been refined to include a dedicated validation set and independent test evaluation.

## Author

**Claudio Antonio Lacarbonara**

Academic project developed at the Polytechnic University of Bari.