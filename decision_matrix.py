import pandas as pd
import numpy as np

def decision_matrix(scores, weights):
    if not isinstance(scores, pd.DataFrame):
        raise ValueError("scores must be a pandas DataFrame (alternatives x criteria)")
    if scores.shape[0] == 0:
        raise ValueError("scores must contain at least one alternative")
    if scores.shape[1] == 0:
        raise ValueError("scores must contain at least one criterion")
    if scores.isna().any().any():
        raise ValueError("Scores table has empty cells")
    if (scores < 1).any().any() or (scores > 5).any().any():
        raise ValueError("Scores must be between 1 and 5")

    criteria = list(scores.columns)

    if isinstance(weights, dict):
        missing = [c for c in criteria if c not in weights]
        extra = [c for c in weights if c not in criteria]
        if missing or extra:
            raise ValueError(
                f"Weights keys must match criteria exactly. "
                f"Missing: {missing}, Extra: {extra}"
            )
        w_series = pd.Series(weights).reindex(criteria)
    elif isinstance(weights, (list, tuple)):
        if len(weights) != len(criteria):
            raise ValueError(
                f"Number of weights ({len(weights)}) must equal "
                f"number of criteria ({len(criteria)})"
            )
        w_series = pd.Series(weights, index=criteria, dtype=float)
    else:
        raise ValueError("weights must be a dict {criterion: weight} or a list")

    if (w_series < 1).any() or (w_series > 5).any():
        raise ValueError("Weights must be between 1 and 5")

    weighted = scores.multiply(w_series, axis=1)

    total = pd.Series(np.sum(weighted.values, axis=1), index=weighted.index)

    rank = total.rank(ascending=False, method="min").astype(int)

    result = pd.DataFrame({"Total": total, "Rank": rank})

    best = total.idxmax()

    return weighted, result, best


if __name__ == "__main__":
    scores = pd.DataFrame(
        {
            "Cost":          [3, 5, 2, 4],
            "Quality":       [4, 2, 5, 3],
            "Delivery Time": [4, 2, 5, 3],
            "Risk":          [5, 2, 4, 3],
        },
        index=["Supplier A", "Supplier B", "Supplier C", "Supplier D"],
    )

    weights = {"Cost": 4, "Quality": 5, "Delivery Time": 3, "Risk": 2}

    weighted, result, best = decision_matrix(scores, weights)

    print("=== Score x Weight matrix ===")
    print(weighted, "\n")
    print("=== Weighted totals and ranks ===")
    print(result, "\n")
    print("Best supplier (rank 1):", best)