import numpy as np
import pandas as pd
import time
from typing import Callable, Dict

def load_data(data_path: str = "data.csv", label_path: str = "label.csv"):
   
    X = pd.read_csv(data_path, header=None).values.astype(float)
    y = pd.read_csv(label_path, header=None).iloc[:, 0].values.astype(int)
    return X, y


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    
    a_sq = np.sum(a ** 2, axis=1, keepdims=True)   
    b_sq = np.sum(b ** 2, axis=1)                  
    ab = a @ b.T                                  
    dists_sq = np.maximum(a_sq + b_sq - 2 * ab, 0.0)
    return np.sqrt(dists_sq)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    sim = a_norm @ b_norm.T
    return 1.0 - sim


def generalized_jaccard_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
   
    n, d = a.shape
    k = b.shape[0]
    batch_size = 400 

    dists = np.empty((n, k), dtype=float)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        A = a[start:end]         

        A_exp = A[:, None, :]    
        B_exp = b[None, :, :]     

        mins = np.minimum(A_exp, B_exp)
        maxs = np.maximum(A_exp, B_exp)

        sum_min = mins.sum(axis=2)              
        sum_max = maxs.sum(axis=2) + 1e-12      
        jaccard_sim = sum_min / sum_max
        dists[start:end] = 1.0 - jaccard_sim

    return dists

def init_centroids(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    indices = rng.choice(X.shape[0], size=K, replace=False)
    return X[indices].copy()


def compute_sse_from_dists(dists: np.ndarray, labels: np.ndarray) -> float:
    return float(np.sum(dists[np.arange(len(labels)), labels] ** 2))


def kmeans(
    X: np.ndarray,
    K: int,
    dist_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_iter: int = 500,
    stop_mode: str = "combined",  
    random_state: int = 42
) -> Dict:
    
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape

    centroids = init_centroids(X, K, rng)
    labels = np.zeros(n_samples, dtype=int)

    prev_centroids = None
    prev_sse = None
    history = []

    start_time = time.time()

    for it in range(max_iter):
        dists = dist_func(X, centroids)
        labels = np.argmin(dists, axis=1)

        sse = compute_sse_from_dists(dists, labels)
        history.append(sse)

        new_centroids = centroids.copy()
        for k in range(K):
            mask = (labels == k)
            if np.any(mask):
                new_centroids[k] = X[mask].mean(axis=0)
            else:
                new_centroids[k] = X[rng.integers(0, n_samples)]

        stop = False

        if stop_mode in ("combined", "no_change"):
            if prev_centroids is not None and np.allclose(new_centroids, centroids):
                stop = True

        if stop_mode in ("combined", "sse_increase"):
            if prev_sse is not None and sse > prev_sse + 1e-8:
                stop = True

        if stop_mode == "max_iter_only" and (it + 1) >= max_iter:
            stop = True

        if stop_mode == "combined" and (it + 1) >= max_iter:
            stop = True

        prev_centroids = centroids
        prev_sse = sse
        centroids = new_centroids

        if stop:
            break

    elapsed = time.time() - start_time

    final_dists = dist_func(X, centroids)
    final_labels = np.argmin(final_dists, axis=1)
    final_sse = compute_sse_from_dists(final_dists, final_labels)

    return {
        "centroids": centroids,
        "labels": final_labels,
        "iterations": it + 1,
        "sse": final_sse,
        "history": history,
        "time": elapsed,
    }

def clustering_accuracy(y_true: np.ndarray, cluster_labels: np.ndarray, K: int) -> float:
    """
    Assign each cluster a label using majority vote and compute accuracy.
    """
    correct = 0
    for k in range(K):
        mask = (cluster_labels == k)
        if np.any(mask):
            true_labels_k = y_true[mask]
            values, counts = np.unique(true_labels_k, return_counts=True)
            majority_label = values[np.argmax(counts)]
            correct += np.sum(true_labels_k == majority_label)
    return correct / len(y_true)

def main():
    X, y_true = load_data("data.csv", "label.csv")
    n_samples, n_features = X.shape
    K = len(np.unique(y_true))
    print(f"Loaded data: {X.shape}, #classes (K) = {K}")

    metrics = {
        "Euclidean": euclidean_distance,
        "Cosine": cosine_distance,
        "Jaccard": generalized_jaccard_distance,
    }

    print("\n===== Q1, Q2, Q3: Combined stopping =====")
    combined_results = {}
    combined_accs = {}

    for name, func in metrics.items():
        print(f"\n>>> Running {name} K-means (combined criteria)...")
        res = kmeans(
            X, K,
            dist_func=func,
            max_iter=500,
            stop_mode="combined",
            random_state=42
        )
        combined_results[name] = res
        acc = clustering_accuracy(y_true, res["labels"], K)
        combined_accs[name] = acc

        print(f"{name} results (combined):")
        print(f"  Iterations : {res['iterations']}")
        print(f"  SSE        : {res['sse']:.4e}")
        print(f"  Time (sec) : {res['time']:.2f}")
        print(f"  Accuracy   : {acc:.4f}")

    print("\n===== Q4: Different stopping conditions =====")

    stop_settings = {
        "no_change": "no_change",
        "sse_increase": "sse_increase",
        "max_iter_100": "max_iter_only",
    }

    for stop_name, stop_mode in stop_settings.items():
        print(f"\n--- Stopping condition: {stop_name} (mode={stop_mode}) ---")
        for metric_name, func in metrics.items():
            if stop_name == "max_iter_100":
                max_iter = 100
            else:
                max_iter = 500

            print(f"\nRunning {metric_name} K-means with stop_mode={stop_mode}, max_iter={max_iter}...")
            res = kmeans(
                X, K,
                dist_func=func,
                max_iter=max_iter,
                stop_mode=stop_mode,
                random_state=42
            )
            print(f"{metric_name} results ({stop_name}):")
            print(f"  Iterations : {res['iterations']}")
            print(f"  SSE        : {res['sse']:.4e}")
            print(f"  Time (sec) : {res['time']:.2f}")


if __name__ == "__main__":
    main()
