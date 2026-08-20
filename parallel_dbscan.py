import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import pairwise_distances

def _region_query_chunk(X_chunk, X_full, eps):
    """
    Find neighbors for a chunk of points.
    Returns a list of arrays, where each array contains indices of neighbors for a point.
    """
    # Calculate distances from points in this chunk to all points
    dists = pairwise_distances(X_chunk, X_full)
    
    chunk_neighbors = []
    for i in range(dists.shape[0]):
        # Find indices where distance <= eps
        neighbors = np.where(dists[i] <= eps)[0]
        chunk_neighbors.append(neighbors)
        
    return chunk_neighbors

class ParallelDBSCAN(BaseEstimator, ClusterMixin):
    def __init__(self, eps=0.5, min_samples=5, n_jobs=-1):
        self.eps = eps
        self.min_samples = min_samples
        self.n_jobs = n_jobs
        self.labels_ = None
        self.core_sample_indices_ = None

    def fit(self, X, y=None):
        n_samples = X.shape[0]
        self.labels_ = np.full(n_samples, -1, dtype=int)  # -1 represents noise
        
        # 1. Parallel Region Query (Find neighbors for all points)
        n_jobs_eff = self.n_jobs
        if n_jobs_eff == -1:
            import os
            n_jobs_eff = os.cpu_count() or 1
        
        # Bypass parallel overhead for single job
        if n_jobs_eff == 1:
            neighbors_list = []
            # Process in one go or chunked sequentially to save memory
            # For consistency with parallel path, let's just call the chunk function
            sub_results = _region_query_chunk(X, X, self.eps)
            neighbors_list = sub_results
        else:
            chunk_size = int(np.ceil(n_samples / n_jobs_eff))
            slices = []
            for i in range(n_jobs_eff):
                start = i * chunk_size
                end = min((i + 1) * chunk_size, n_samples)
                if start < end:
                    slices.append(slice(start, end))
            
            # The result will be a list of lists of neighbor arrays
            # Use prefer='threads' to avoid process overhead, as pairwise_distances releases GIL
            results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(_region_query_chunk)(X[s], X, self.eps) 
                for s in slices
            )
            
            # Flatten the list of lists
            neighbors_list = [item for sublist in results for item in sublist]
        
        # 2. Cluster Expansion (Sequential)
        # Identify core points
        core_points = []
        for i, neighbors in enumerate(neighbors_list):
            if len(neighbors) >= self.min_samples:
                core_points.append(i)
                
        self.core_sample_indices_ = np.array(core_points)
        
        cluster_id = 0
        visited = np.zeros(n_samples, dtype=bool)
        
        for i in range(n_samples):
            if visited[i]:
                continue
            
            visited[i] = True
            
            # If not a core point, it's initially noise (already -1)
            # However, if it's reachable from a core point later, it will be updated.
            # Standard DBSCAN: iterate through points. If point is core, start new cluster.
            
            my_neighbors = neighbors_list[i]
            if len(my_neighbors) < self.min_samples:
                self.labels_[i] = -1 # Noise
                continue
                
            # Start a new cluster
            self.labels_[i] = cluster_id
            seeds = list(my_neighbors) # Use list for dynamic appending
            
            # Process seeds
            # Note: We iterate through seeds. If a seed is a core point, we add its neighbors.
            seed_idx = 0
            while seed_idx < len(seeds):
                curr_point = seeds[seed_idx]
                seed_idx += 1
                
                if visited[curr_point]:
                    if self.labels_[curr_point] == -1:
                        self.labels_[curr_point] = cluster_id
                    continue
                    
                visited[curr_point] = True
                self.labels_[curr_point] = cluster_id
                
                curr_neighbors = neighbors_list[curr_point]
                if len(curr_neighbors) >= self.min_samples:
                    # Add new neighbors to seeds if not already there?
                    # Standard Algo: append all neighbors to seeds
                    # To avoid duplicates in seeds, we can use a set, but classic impl just appends 
                    # and handles visited check.
                    for n in curr_neighbors:
                         if not visited[n]:
                             seeds.append(n) # Potential dupes, but handled by visited check
            
            cluster_id += 1
            
        return self

