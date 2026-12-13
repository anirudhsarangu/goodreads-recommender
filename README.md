# Goodreads recommender: six prediction tasks

CSE 258 (Recommender Systems, UCSD, Fall 2026), Assignment 1. This is a solution to six recommendation tasks on Goodreads book interactions, ranked on a class leaderboard.

- **Code:** [`assignment1.py`](assignment1.py). One script solves all six tasks.
- **Write-up:** [`writeup.txt`](writeup.txt). It covers the method for each task and the validation results.

## Tasks and approach

| Task | What is predicted | Approach | Held-out score | Leaderboard rank |
|---|---|---|---|---|
| 1 | Rating (MSE) | Out-of-fold stacked LightGBM regressor on biased MF, a bias-only model, user/item statistics, and item- and user-kNN residual features | MSE 0.546 | 217 |
| 2 | Which of two books the user read (accuracy) | BPR with popularity-sampled negatives, ALS, FISM-style BPR, EASE and item co-occurrence features; blend of LightGBM pairs, CatBoost and a siamese network | 0.950 | 30 |
| 3 | Rating, with timestamps (MSE) | As task 1, plus the ratings of the same user's and item's interactions nearest in time | MSE 0.686 | 197 |
| 4 | Which of two books the user read, at a given time | As task 2, plus time-aware BPR with user drift (timeSVD++ idea), time-local FISM, a BERT4Rec-style transformer and session co-occurrence | 0.940 | **23** |
| 5 | Which of two books is the user's next read | As task 2, plus sequential models: FPMC and SASRec (PyTorch) | 0.927 | 32 |
| 6 | Time until a user's next interaction (MAE) | LightGBM (L1) and an MLP on gap history and item-timing features with an end-of-activity correction, averaged with a second model trained on "virtual end date" pseudo-targets | 8.26M on the public leaderboard | 72 |

Held-out scores are 5-fold cross-validation accuracy for tasks 2, 4 and 5, and held-out MSE on nonzero ratings for tasks 1 and 3.

## Validation setup

For every task, a validation set is built to mimic the test set:
- held-out interactions paired with negatives sampled by popularity, which is how the test negatives were drawn;
- for tasks 2, 4, 5 and 6, the split is by user.

Features for training rows are computed out-of-fold, so no row's features ever see its own label.

## Running it

The course-provided data files (`tasks_1_2_train.csv`, `task_N_test.csv`, etc.) are not included in this repo.

```bash
pip install -r requirements.txt
A1_DATA=/path/to/data python assignment1.py          # all six tasks (~2.5 h on a laptop)
A1_DATA=/path/to/data python assignment1.py 2 4      # selected tasks only
```

Each run writes `task_N_predictions.csv` to the current directory and prints the held-out validation scores.
