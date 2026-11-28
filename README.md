# Netflix Prize — SVD Recommender System

A collaborative filtering recommender system inspired by the Netflix Prize challenge, based on Singular Value Decomposition (SVD) and low-rank matrix approximation.

## Project Overview

The objective of this project is to predict missing user ratings by identifying latent preference patterns in a sparse user-item matrix.

The project explores dimensionality reduction techniques to address the challenges of recommendation systems, including data sparsity and high dimensionality.

## Dataset

The project uses the MovieLens 1M dataset, provided by the GroupLens Research Lab.

- 6,040 users
- 3,706 rated movies
- 1,000,209 ratings
- Rating scale: 1–5
- Matrix sparsity: approximately 95.5%

Dataset: https://grouplens.org/datasets/movielens/1m/

The approach was also evaluated on the Anime Ratings Dataset to explore its applicability to a different recommendation domain.

## Methodology

1. Data preprocessing and ID remapping.
2. User-based dataset splitting.
3. User-item rating matrix construction.
4. User mean centering and missing value handling.
5. Singular Value Decomposition (SVD).
6. Low-rank matrix reconstruction.
7. Latent factor selection.
8. Prediction and performance evaluation.

## Model Evaluation

Model performance is evaluated using:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Absolute error distribution
- Error percentiles
- Actual vs. predicted ratings

Different numbers of latent factors are evaluated to investigate the trade-off between model complexity and predictive accuracy.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib

## Project Structure

```text
.
├── main.py
├── reconstruct_k.py
├── rmse_on_test.py
├── split_by_user.py
├── requirements.txt
├── .gitignore
├── README.md
└── netflix_prize_report.pdf
```

- `main.py`: Main recommendation and evaluation pipeline.
- `reconstruct_k.py`: Low-rank matrix reconstruction and rating prediction.
- `rmse_on_test.py`: RMSE calculation.
- `split_by_user.py`: User-based dataset splitting.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the MovieLens 1M dataset, create a `data` directory in the project root and place the ratings file inside it as `film_ratings.dat`.

## Usage

```bash
python main.py
```

## Limitations and Future Improvements

- Cold-start problem.
- Missing rating approximation.
- Computational cost of full SVD.
- Limited ability to capture nonlinear relationships.
- Implementation of Funk SVD.
- Hybrid recommendation approaches.
- Temporal analysis of user preferences.

## Project Presentation

The original academic presentation is available here:

[Project Presentation](netflix_prize_report.pdf)

## Author

Claudio Antonio Lacarbonara

Academic project developed at the Polytechnic University of Bari.