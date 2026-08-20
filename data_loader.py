import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, make_blobs
from sklearn.preprocessing import StandardScaler
import os
import GEOparse
import requests
import tarfile
import shutil

def _download_file(url, filepath):
    """
    Helper to download a file from a URL.
    """
    print(f"Downloading from {url}...")
    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    f.write(chunk)
            print("Download successful.")
            return True
        else:
            print(f"Download failed with status code {response.status_code}")
            return False
    except Exception as e:
        print(f"Download failed: {e}")
        return False

def _download_geo_https(geo_id, destdir):
    """
    Helper to download GEO data via HTTPS (bypassing FTP issues).
    """
    if not os.path.exists(destdir):
        os.makedirs(destdir)
        
    filepath = os.path.join(destdir, f"{geo_id}.soft.gz")
    if os.path.exists(filepath):
        print(f"File already exists at {filepath}")
        return filepath

    # Construct URL based on ID type
    if geo_id.startswith("GDS"):
        try:
            num = int(geo_id[3:])
            group = num // 1000
            if group == 0:
                dir_name = "GDSnnn"
            else:
                dir_name = f"GDS{group}nnn"
            
            url = f"https://ftp.ncbi.nlm.nih.gov/geo/datasets/{dir_name}/{geo_id}/soft/{geo_id}.soft.gz"
        except ValueError:
            print(f"Invalid GDS ID format: {geo_id}")
            return None
    else:
        # GSE or other not fully supported in this simple fallback
        print("HTTPS fallback currently optimized for GDS datasets.")
        return None

    if _download_file(url, filepath):
        return filepath
    return None

def load_uci_tcga(destdir="./data"):
    """
    Download and load the UCI TCGA PANCAN dataset.
    """
    if not os.path.exists(destdir):
        os.makedirs(destdir)
    
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00401/TCGA-PANCAN-HiSeq-801x20531.tar.gz"
    tar_path = os.path.join(destdir, "TCGA-PANCAN-HiSeq-801x20531.tar.gz")
    extract_path = os.path.join(destdir, "TCGA-PANCAN-HiSeq-801x20531")
    csv_path = os.path.join(extract_path, "data.csv")
    
    # Download if not exists
    if not os.path.exists(tar_path) and not os.path.exists(csv_path):
        if not _download_file(url, tar_path):
            raise Exception("Failed to download UCI dataset.")
            
    # Extract if not extracted
    if not os.path.exists(csv_path):
        print("Extracting dataset...")
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=destdir)
            print("Extraction successful.")
        except Exception as e:
             raise Exception(f"Failed to extract tar.gz: {e}")
    
    # Load Data
    print(f"Loading CSV from {csv_path}...")
    # The dataset usually has a data.csv and labels.csv inside the extracted folder
    # We might need to adjust paths if the structure is slightly different (e.g. nested folder)
    # The tar usually creates a folder named "TCGA-PANCAN-HiSeq-801x20531"
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, index_col=0)
        X = df.values
        
        # Try loading labels
        labels_path = os.path.join(extract_path, "labels.csv")
        y = None
        if os.path.exists(labels_path):
            labels_df = pd.read_csv(labels_path, index_col=0)
            # Encode string labels to integers
            y = pd.factorize(labels_df.iloc[:, 0])[0]
            
        return X, y
    else:
        raise FileNotFoundError(f"CSV file not found at {csv_path}")

def load_gene_expression_data(source='synthetic', n_samples=1000, n_features=500, local_path=None, geo_id='GDS1615'):
    """
    Load gene expression data from various sources.
    
    Args:
        source (str): 'synthetic', 'openml', 'geo', 'uci', 'url', or 'local'.
        n_samples (int): Number of samples for synthetic data.
        n_features (int): Number of features (genes) for synthetic data.
        local_path (str): Path to local CSV file if source is 'local'.
        geo_id (str): GEO ID (e.g., 'GDS1615') for NCBI GEO data.
        
    Returns:
        X (np.ndarray): Normalized gene expression matrix (samples x genes).
        y (np.ndarray or None): Labels if available.
    """
    print(f"Loading data from {source}...")
    
    if source == 'synthetic':
        X, y = make_blobs(n_samples=n_samples, n_features=n_features, centers=5, random_state=42)
        # Add some noise to simulate gene expression noise
        noise = np.random.normal(0, 0.5, X.shape)
        X += noise
        
    elif source == 'openml':
        try:
            print("Fetching 'gene-expression-cancer-RNA-Seq' from OpenML...")
            data = fetch_openml(name='gene-expression-cancer-RNA-Seq', version=1, as_frame=True)
            X = data.data.values
            y = data.target.values
        except Exception as e:
            print(f"Failed to fetch from OpenML: {e}. Trying UCI fallback...")
            return load_gene_expression_data(source='uci')

    elif source == 'uci':
        try:
            X, y = load_uci_tcga()
        except Exception as e:
            print(f"Failed to load from UCI: {e}. Falling back to synthetic.")
            return load_gene_expression_data(source='synthetic', n_samples=n_samples, n_features=n_features)

    elif source == 'geo':
        try:
            destdir = "./data"
            
            # Try HTTPS download first (more robust than FTP)
            filepath = _download_geo_https(geo_id, destdir)
            
            if filepath:
                print(f"Parsing {filepath}...")
                gse = GEOparse.get_GEO(filepath=filepath)
            else:
                print(f"HTTPS download failed/skipped. Trying GEOparse default (FTP)...")
                gse = GEOparse.get_GEO(geo=geo_id, destdir=destdir)
            
            # For GDS datasets, table contains the data
            if geo_id.startswith("GDS"):
                df = gse.table
                # GDS table usually has ID_REF, IDENTIFIER, and then sample columns
                # We need to drop metadata columns. 
                # Usually sample columns start with GSM
                sample_cols = [c for c in df.columns if c.startswith('GSM')]
                if not sample_cols:
                    # Fallback strategy: assume all float columns are samples
                    sample_cols = df.select_dtypes(include=[float]).columns
                
                # Transpose so rows are samples, columns are genes
                X = df[sample_cols].T.values
                y = None # Metadata might be in gse.columns
            else:
                # Handle GSE Series Matrix
                # Usually we want the first platform
                if len(gse.gpls) > 0:
                    gpl = list(gse.gpls.values())[0]
                    # This is complex for GSE, sticking to GDS is safer for simple table access
                    # But often people use GSE matrix
                    pass
                # Simplification: Use the pivot table if available or assume synthetic fallback if complex
                print("GSE parsing is complex. Please use GDS ID or synthetic for this demo.")
                return load_gene_expression_data(source='synthetic', n_samples=n_samples, n_features=n_features)

        except Exception as e:
            print(f"Failed to load GEO data: {e}. Falling back to synthetic.")
            return load_gene_expression_data(source='synthetic', n_samples=n_samples, n_features=n_features)

    elif source == 'local':
        if local_path and os.path.exists(local_path):
            df = pd.read_csv(local_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            X = df[numeric_cols].values
            y = None 
        else:
            raise FileNotFoundError(f"File not found: {local_path}")
            
    else:
        raise ValueError("Unknown source")

    # Handle NaN
    if np.isnan(X).any():
        print("Data contains NaNs. Filling with 0.")
        X = np.nan_to_num(X)

    # Preprocessing: Standardization
    print(f"Data loaded. Shape: {X.shape}. Normalizing...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y

if __name__ == "__main__":
    # Test loading
    X, y = load_gene_expression_data(source='synthetic')
    print("Synthetic data shape:", X.shape)
