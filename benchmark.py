import time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, davies_bouldin_score
from parallel_kmeans import ParallelKMeans
from parallel_dbscan import ParallelDBSCAN
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def benchmark_clustering(X, y=None, algorithms=None, dataset_name="Dataset"):
    """
    Benchmark clustering algorithms.
    
    Args:
        X (np.ndarray): Data matrix.
        y (np.ndarray): True labels (optional, for ARI).
        algorithms (dict): Dictionary of name -> (algorithm_instance, is_parallel).
        dataset_name (str): Name of dataset for reporting.
        
    Returns:
        results (pd.DataFrame): Benchmark results.
    """
    results = []
    
    if algorithms is None:
        algorithms = {
            'Sklearn KMeans': (KMeans(n_clusters=5, random_state=42), False),
            'Parallel KMeans': (ParallelKMeans(n_clusters=5, random_state=42, n_jobs=-1), True),
            'Sklearn DBSCAN': (DBSCAN(eps=0.5, min_samples=5), False),
            'Parallel DBSCAN': (ParallelDBSCAN(eps=0.5, min_samples=5, n_jobs=-1), True)
        }
    
    print(f"\nBenchmarking on {dataset_name} (Shape: {X.shape})...")
    
    for name, (algo, is_parallel) in algorithms.items():
        print(f"Running {name}...")
        start_time = time.time()
        try:
            algo.fit(X)
            elapsed = time.time() - start_time
            
            labels = algo.labels_
            
            # Metrics
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            print(f"  -> Time: {elapsed:.4f}s, Clusters: {n_clusters}")
            
            if n_clusters < 2:
                sil = np.nan
                db = np.nan
            else:
                sil = silhouette_score(X, labels)
                db = davies_bouldin_score(X, labels)
                
            ari = adjusted_rand_score(y, labels) if y is not None else np.nan
            
            results.append({
                'Dataset': dataset_name,
                'Algorithm': name,
                'Time (s)': elapsed,
                'Silhouette': sil,
                'Davies-Bouldin': db,
                'ARI': ari,
                'Clusters': n_clusters
            })
            
        except Exception as e:
            print(f"  -> Failed: {e}")
            results.append({
                'Dataset': dataset_name,
                'Algorithm': name,
                'Time (s)': np.nan,
                'Silhouette': np.nan,
                'Davies-Bouldin': np.nan,
                'ARI': np.nan,
                'Clusters': 0
            })
            
    df = pd.DataFrame(results)
    return df


if __name__ == "__main__":
    # Test
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=1000, n_features=20, centers=5)
    df = benchmark_clustering(X, dataset_name="Test")
    print(df)

