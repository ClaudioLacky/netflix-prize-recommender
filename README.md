# SVD-Based Movie Recommender System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

## Project Overview

This academic project explores movie rating prediction through
collaborative filtering and Singular Value Decomposition (SVD),
inspired by the Netflix Prize challenge.

The objective is to estimate unknown ratings by extracting latent
preference patterns from a sparse user-item matrix.

The project focuses on dimensionality reduction, low-rank matrix
approximation, hyperparameter selection, and experimental evaluation.

## Dataset

The experiments use the MovieLens 1M dataset, provided by the
GroupLens Research Lab.

| Dataset Characteristic | Value |
|---|---:|
| Users | 6,040 |
| Movies | 3,706 |
| Ratings | 1,000,209 |
| Rating scale | 1–5 |
| Matrix density | 4.47% |
| Matrix sparsity | 95.53% |

Dataset: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

### User-Item Matrix Sparsity

The following visualization represents the observed ratings in
the training user-item matrix.

![Training Matrix Sparsity](figures/matrix_sparsity.png)

## Methodology

The recommendation pipeline includes the following steps:

1. Dataset loading and preprocessing.
2. Mapping user and movie identifiers to matrix indices.
3. Splitting ratings into training, validation, and test sets.
4. Constructing the training user-item matrix.
5. Centering ratings using training user means.
6. Replacing missing centered ratings with zeros.
7. Applying Singular Value Decomposition.
8. Selecting the number of latent factors on the validation set.
9. Evaluating the selected model on the independent test set.

### Dataset Splitting

Ratings are randomly partitioned for each user using a fixed
random seed of 42.

| Subset | Ratings | Percentage |
|---|---:|---:|
| Training | 797,758 | 79.76% |
| Validation | 97,383 | 9.74% |
| Test | 105,068 | 10.50% |

The training set is used to construct the rating matrix and
compute its decomposition.

The validation set is used to select the number of latent factors.
The test set is reserved for the final evaluation.

### Singular Value Decomposition

The centered user-item matrix is decomposed as follows:

$$
R_c = U \Sigma V^T
$$

A low-rank approximation is obtained by retaining the first
$k$ singular components:

$$
\hat{R}_c = U_k \Sigma_k V_k^T
$$

![Singular Value Decomposition](figures/svd_decomposition.png)

Predicted ratings are obtained by restoring the user means
and clipping the reconstructed values to the original rating
range of 1–5.

## Hyperparameter Selection

Different numbers of latent factors are evaluated using the
Root Mean Squared Error (RMSE) on the validation set.

| Latent Factors (k) | Validation RMSE |
|---:|---:|
| 5 | 0.969568 |
| 10 | 0.959912 |
| **20** | **0.955280** |
| 50 | 0.961282 |
| 100 | 0.974612 |

![Validation RMSE](figures/validation_rmse.png)

Among the evaluated configurations, **k = 20** provides
the lowest validation RMSE.

Higher values of k result in increased validation error,
suggesting that additional components do not necessarily
improve predictive performance.

## Experimental Results

The selected configuration is evaluated on 105,068 previously
held-out test ratings.

| Evaluation Metric | Value |
|---|---:|
| Selected latent factors | 20 |
| Validation RMSE | 0.9553 |
| **Test RMSE** | **0.9608** |
| **Test MAE** | **0.7607** |
| Mean Squared Error | 0.9230 |
| Maximum absolute error | 3.7481 |
| 90th percentile absolute error | 1.5524 |
| 95th percentile absolute error | 1.9016 |
| Errors of at least 3 rating points | 242 |
| Large error percentage | 0.23% |
| Total test predictions | 105,068 |

### Prediction Error Distribution

![Prediction Error Distribution](figures/error_distribution.png)

The model produces an average absolute prediction error
of approximately 0.76 rating points.

The validation and test RMSE values are relatively close,
indicating similar predictive performance across the two
held-out subsets.

## Project Structure

```
netflix-prize-recommender/
├── figures/
│   ├── svd_decomposition.png
│   ├── matrix_sparsity.png
│   ├── validation_rmse.png
│   └── error_distribution.png
├── main.py
├── compute_rmse.py
├── reconstruct_k.py
├── split_by_user.py
├── requirements.txt
├── netflix_prize_report.pdf
├── .gitignore
└── README.md
```

| File | Description |
|---|---|
| `main.py` | Main experimental pipeline |
| `compute_rmse.py` | Prediction error evaluation |
| `reconstruct_k.py` | Low-rank matrix reconstruction |
| `split_by_user.py` | User-based dataset partitioning |
| `requirements.txt` | Python dependencies |
| `figures/` | Experimental visualizations |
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

Download the [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/).

Create a directory named `data` in the project root.
Extract the original `ratings.dat` file and rename it
to `film_ratings.dat`.

The expected dataset path is:

```
data/film_ratings.dat
```

## Usage

Run the main experimental pipeline:

```bash
python main.py
```

The program preprocesses the dataset, computes the matrix
decomposition, evaluates candidate latent dimensions, and
reports the final test metrics.

It also displays visualizations of matrix sparsity, validation
RMSE, prediction errors, and actual versus predicted ratings.

## Technologies

- Python
- NumPy
- pandas
- Matplotlib
- Singular Value Decomposition
- Collaborative Filtering
- Statistical Model Evaluation

## Limitations

- The model relies exclusively on historical user ratings.
- Missing ratings are approximated through mean centering
  and zero filling.
- Standard SVD does not directly optimize an objective
  defined exclusively over observed ratings.
- Full matrix decomposition can be computationally expensive.
- The approach does not explicitly address the cold-start problem.
- Evaluation focuses on rating prediction rather than
  ranking-based recommendation metrics.
- Experiments are limited to a single dataset.
- No comparative baseline is included in the current evaluation.

## Future Improvements

- Implement optimization-based matrix factorization methods.
- Compare performance against simple recommendation baselines.
- Investigate hybrid recommendation approaches.
- Introduce ranking metrics such as Precision@K and NDCG.
- Explore temporal changes in user preferences.
- Evaluate the methodology on additional datasets.

## Project Presentation

The original academic presentation is available here:

[Project Presentation (PDF)](netflix_prize_report.pdf)

The implementation was subsequently updated to include
a dedicated validation set for hyperparameter selection
and an independent test set for final evaluation.

The original presentation predates these methodological changes.

## Author

**Claudio Antonio Lacarbonara**

Academic project developed at the Polytechnic University of Bari.

[LinkedIn](https://www.linkedin.com/in/claudio-antonio-lacarbonara)
