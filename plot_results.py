import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os

def plot_benchmark_results(df, dataset_name):
    """
    Plot quality and time benchmarks from dataframe.
    Averages multiple runs if present.
    """
    # Filter for specific dataset if column exists
    if 'Dataset' in df.columns:
        df = df[df['Dataset'] == dataset_name]
        
    if df.empty:
        print(f"No data found for dataset: {dataset_name}")
        return

    # Calculate averages for each algorithm (in case of multiple runs)
    numeric_cols = ['Time (s)', 'Silhouette', 'Davies-Bouldin', 'ARI', 'Clusters']
    df_avg = df.groupby('Algorithm')[numeric_cols].mean().reset_index()
    
    # Separate KMeans and DBSCAN algorithms
    df_kmeans = df_avg[df_avg['Algorithm'].str.contains('KMeans', case=False)]
    df_dbscan = df_avg[df_avg['Algorithm'].str.contains('DBSCAN', case=False)]
    
    # 1. Execution Time Comparison (KMeans left, DBSCAN right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    if not df_kmeans.empty:
        sns.barplot(data=df_kmeans, x='Algorithm', y='Time (s)', ax=ax1)
        ax1.set_title(f'KMeans - Execution Time ({dataset_name})')
        ax1.set_ylabel('Time (s)')
        ax1.tick_params(axis='x', rotation=45)
    
    if not df_dbscan.empty:
        sns.barplot(data=df_dbscan, x='Algorithm', y='Time (s)', ax=ax2)
        ax2.set_title(f'DBSCAN - Execution Time ({dataset_name})')
        ax2.set_ylabel('Time (s)')
        ax2.tick_params(axis='x', rotation=45)
    
    plt.suptitle(f'Execution Time Comparison - {dataset_name} (Average of 5 runs)', y=1.02)
    plt.tight_layout()
    filename = f'./plots/{dataset_name}/{dataset_name}_time_benchmark.png'
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    print(f"Saved {filename}")
    
    # 2. Silhouette Score Comparison (KMeans left, DBSCAN right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    if not df_kmeans.empty:
        sns.barplot(data=df_kmeans, x='Algorithm', y='Silhouette', ax=ax1)
        ax1.set_title(f'KMeans - Clustering Quality ({dataset_name})')
        ax1.set_ylabel('Silhouette Score')
        ax1.tick_params(axis='x', rotation=45)
    
    if not df_dbscan.empty:
        sns.barplot(data=df_dbscan, x='Algorithm', y='Silhouette', ax=ax2)
        ax2.set_title(f'DBSCAN - Clustering Quality ({dataset_name})')
        ax2.set_ylabel('Silhouette Score')
        ax2.tick_params(axis='x', rotation=45)
    
    plt.suptitle(f'Clustering Quality (Silhouette) - {dataset_name} (Average of 5 runs)', y=1.02)
    plt.tight_layout()
    filename = f'./plots/{dataset_name}/{dataset_name}_quality_benchmark.png'
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    print(f"Saved {filename}")

def plot_scalability_results(df, dataset_name):
    """
    Plot scalability (speedup) from dataframe.
    Averages multiple runs if present.
    """
    if 'Dataset' in df.columns:
        df = df[df['Dataset'] == dataset_name]
        
    if df.empty:
        print(f"No scalability data found for dataset: {dataset_name}")
        return

    # Calculate averages for each algorithm and n_jobs combination
    df_avg = df.groupby(['Algorithm', 'n_jobs'])['Time'].mean().reset_index()
    
    plt.figure(figsize=(10, 6))
    for name, group in df_avg.groupby('Algorithm'):
        # Ensure sorted by n_jobs
        group = group.sort_values('n_jobs')
        plt.plot(group['n_jobs'], group['Time'], marker='o', label=name, linewidth=2, markersize=8)
        
    plt.xlabel('Number of Jobs')
    plt.ylabel('Execution Time (s)')
    plt.title(f'Scalability Analysis - {dataset_name} (Average of 5 runs)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    filename = f"./plots/{dataset_name}/{dataset_name}_scalability_analysis.png"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename)
    plt.close()
    print(f"Saved {filename}")

def main():
    parser = argparse.ArgumentParser(description="Generate plots from benchmark CSV results")
    parser.add_argument('--dataset', type=str, required=True, help='Name of dataset to plot (e.g. uci, synthetic, openml)')
    args = parser.parse_args()
    
    # Load Benchmark Results
    bench_file = "benchmark_results.csv"
    if os.path.exists(bench_file):
        print(f"Reading {bench_file}...")
        df_bench = pd.read_csv(bench_file)
        plot_benchmark_results(df_bench, args.dataset)
    else:
        print(f"File not found: {bench_file}")
        
    # Load Scalability Results
    scale_file = "scalability_results.csv"
    if os.path.exists(scale_file):
        print(f"Reading {scale_file}...")
        df_scale = pd.read_csv(scale_file)
        plot_scalability_results(df_scale, args.dataset)
    else:
        print(f"File not found: {scale_file}")

if __name__ == "__main__":
    main()

