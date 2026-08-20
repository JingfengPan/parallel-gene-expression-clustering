import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import pairwise_distances_argmin_min

def _assign_labels_chunk(X_chunk, centers):
    """
    Helper function to assign labels for a chunk of data.
    Finds the index of the nearest center for each point in X_chunk.
    """
    labels, _ = pairwise_distances_argmin_min(X_chunk, centers)
    return labels

class ParallelKMeans(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=8, max_iter=300, tol=1e-4, n_jobs=-1, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def fit(self, X, y=None):
        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)
        
        # 1. Initialization: K-Means++ or random
        # For simplicity, using random initialization of centroids from data points
        initial_indices = rng.permutation(n_samples)[:self.n_clusters]
        self.cluster_centers_ = X[initial_indices].copy()
        
        for iteration in range(self.max_iter):
            old_centers = self.cluster_centers_.copy()
            
            # 2. Assignment Step (Parallelized)
            # Split X into chunks for parallel processing
            # We use joblib to compute nearest centroid for chunks of data
            
            # Determine chunk size - Dynamic based on overhead
            n_jobs_eff = self.n_jobs
            if n_jobs_eff == -1:
                import os
                n_jobs_eff = os.cpu_count() or 1
            
            # If n_jobs is 1, bypass Parallel overhead completely
            if n_jobs_eff == 1:
                self.labels_ = _assign_labels_chunk(X, self.cluster_centers_)
            else:
                chunk_size = int(np.ceil(n_samples / n_jobs_eff))
                slices = []
                for i in range(n_jobs_eff):
                    start = i * chunk_size
                    end = min((i + 1) * chunk_size, n_samples)
                    if start < end:
                        slices.append(slice(start, end))
                
                # Execute parallel assignment
                results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                    delayed(_assign_labels_chunk)(X[s], self.cluster_centers_) 
                    for s in slices
                )
                self.labels_ = np.concatenate(results)
            
            # 3. Update Step (Compute new centroids)
            # This part is fast enough to do sequentially usually, 
            # but can also be parallelized by computing partial sums.
            # Here we do it sequentially for simplicity as reducing is fast.
            new_centers = np.zeros_like(self.cluster_centers_)
            counts = np.zeros(self.n_clusters)
            
            for k in range(self.n_clusters):
                mask = (self.labels_ == k)
                if np.any(mask):
                    new_centers[k] = X[mask].mean(axis=0)
                    counts[k] = np.sum(mask)
                else:
                    # Handle empty cluster: reinitialize to a random point
                    new_centers[k] = X[rng.choice(n_samples)]
            
            self.cluster_centers_ = new_centers
            
            # Check convergence
            center_shift = np.sum((self.cluster_centers_ - old_centers) ** 2)
            if center_shift < self.tol:
                break
                
        return self

