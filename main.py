import os
# Set environment variables to limit BLAS threads to 1 so that our parallel loop 
# (which spawns n_jobs) doesn't oversubscribe the CPU.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend to avoid thread issues
import matplotlib.pyplot as plt
import argparse
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from data_loader import load_gene_expression_data
from parallel_kmeans import ParallelKMeans
from parallel_dbscan import ParallelDBSCAN
from benchmark import benchmark_clustering

def estimate_eps(X, k=5):
    """
    Estimate epsilon for DBSCAN using k-distance graph.
    Returns the distance at the 'elbow' (heuristic: 90th percentile of k-distances).
    """
    if X.shape[0] > 10000:
        # Sample for speed
        idx = np.random.choice(X.shape[0], 2000, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X
        
    nbrs = NearestNeighbors(n_neighbors=k).fit(X_sample)
    distances, _ = nbrs.kneighbors(X_sample)
    k_dist = distances[:, -1]
    k_dist.sort()
    
    # Heuristic: Take the value at the knee. 
    # Simple heuristic: 90th percentile or 95th
    eps = np.percentile(k_dist, 90)
    print(f"Estimated eps (90th percentile of {k}-NN dist): {eps:.4f}")
    return eps

def plot_clusters(X, labels, title, filename):
    """
    Visualize clusters using PCA (2D).
    """
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.jet(np.linspace(0, 1, len(unique_labels)))
    
    for i, l in enumerate(unique_labels):
        mask = (labels == l)
        label_name = f'Cluster {l}' if l != -1 else 'Noise'
        color = 'k' if l == -1 else colors[i]
        alpha = 0.3 if l == -1 else 0.6
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[color], label=label_name, alpha=alpha, s=20)
    
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Plot saved to {filename}")

def scalability_analysis(X, AlgoClass, name, params, jobs_list=[1, 2, 4]):
    results = []
    print(f"\nRunning Scalability Analysis for {name}...")
    for n_jobs in jobs_list:
        print(f"  Running with n_jobs={n_jobs}...")
        start = time.time()
        model = AlgoClass(n_jobs=n_jobs, **params)
        model.fit(X)
        elapsed = time.time() - start
        results.append({'n_jobs': n_jobs, 'Time': elapsed, 'Algorithm': name})
        print(f"    -> Time: {elapsed:.4f}s")
    return pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(description="Gene Expression Clustering Benchmark")
    parser.add_argument('--source', type=str, default='uci', choices=['synthetic', 'openml', 'geo', 'uci', 'local'], help='Data source')
    parser.add_argument('--geo_id', type=str, default='GDS1615', help='GEO ID for download (e.g. GDS1615)')
    parser.add_argument('--samples', type=int, default=20000, help='Samples for synthetic data')
    parser.add_argument('--features', type=int, default=5000, help='Features for synthetic data')
    parser.add_argument('--file', type=str, help='Path to local file')
    
    args = parser.parse_args()
    
    # 1. Load Data
    print("--- 1. Data Loading ---")
    X, y = load_gene_expression_data(source=args.source, 
                                     n_samples=args.samples, 
                                     n_features=args.features, 
                                     local_path=args.file,
                                     geo_id=args.geo_id)
    
    # 2. Comparison Benchmark (Accuracy & Baseline Speed)
    print("\n--- 2. Performance Comparison (vs Sklearn) ---")
    
    # K-Means Params
    kmeans_params = {'n_clusters': 5, 'max_iter': 100, 'tol': 1e-4}
    
    # DBSCAN Params (Auto-tune eps)
    eps = estimate_eps(X)
    dbscan_params = {'eps': eps, 'min_samples': 5}
    
    algorithms = {
        'Sklearn KMeans': (KMeans(n_clusters=5, random_state=42), False),
        'Custom Parallel KMeans': (ParallelKMeans(n_jobs=-1, **kmeans_params), True),
        'Sklearn DBSCAN': (DBSCAN(**dbscan_params), False),
        'Custom Parallel DBSCAN': (ParallelDBSCAN(n_jobs=-1, **dbscan_params), True)
    }
    
    df_bench = benchmark_clustering(X, y, algorithms, dataset_name=args.source)
    print("\nBenchmark Results:")
    print(df_bench)
    
    # Save results (Append mode - allow duplicates)
    bench_file = "benchmark_results.csv"
    if os.path.exists(bench_file):
        try:
            existing_df = pd.read_csv(bench_file)
            df_bench = pd.concat([existing_df, df_bench], ignore_index=True)
        except Exception as e:
            print(f"Warning: Could not read existing benchmark results: {e}")
    
    df_bench.to_csv(bench_file, index=False)
    print(f"Benchmark results saved to {bench_file}")
    
    # 3. Scalability Analysis (Speedup vs Cores)
    print("\n--- 3. Scalability Analysis ---")
    max_cores = os.cpu_count() or 4
    # jobs_list = [1, 2, 4, 8] filtered by max_cores
    jobs_list = [n for n in [1, 2, 4, 8, 16] if n <= max_cores]
    if not jobs_list: jobs_list = [1]
    
    df_scale_km = scalability_analysis(X, ParallelKMeans, "Parallel KMeans", kmeans_params, jobs_list)
    df_scale_db = scalability_analysis(X, ParallelDBSCAN, "Parallel DBSCAN", dbscan_params, jobs_list)
    
    df_scale = pd.concat([df_scale_km, df_scale_db])
    df_scale['Dataset'] = args.source
    
    scale_file = "scalability_results.csv"
    if os.path.exists(scale_file):
        try:
            existing_scale = pd.read_csv(scale_file)
            df_scale = pd.concat([existing_scale, df_scale], ignore_index=True)
        except Exception as e:
            print(f"Warning: Could not read existing scalability results: {e}")
            
    df_scale.to_csv(scale_file, index=False)
    print(f"Scalability results saved to {scale_file}")
    
    # 4. Visualization of Best Clusters
    print("\n--- 4. Visualization ---")
    plot_dir = f"./plots/{args.source}"
    os.makedirs(plot_dir, exist_ok=True)
    # KMeans
    km = ParallelKMeans(n_jobs=-1, **kmeans_params).fit(X)
    plot_clusters(X, km.labels_, "Parallel K-Means Clustering Results", f"{plot_dir}/{args.source}_kmeans_clusters.png")
    
    # DBSCAN
    db = ParallelDBSCAN(n_jobs=-1, **dbscan_params).fit(X)
    plot_clusters(X, db.labels_, "Parallel DBSCAN Clustering Results", f"{plot_dir}/{args.source}_dbscan_clusters.png")
    
    print("\nAll tasks completed successfully. Check the output PNG and CSV files.")

if __name__ == "__main__":
    main()
