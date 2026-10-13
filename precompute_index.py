"""
Precompute Catalog Embeddings, FAISS Index, and DBSCAN Clusters
Matches the exact methodology from Task 1, Task 2, and Task 3 notebooks:
- 1000 product sample catalog
- CLIP 512-d normalized embeddings
- FAISS IndexFlatIP
- DBSCAN clustering (eps=0.15, min_samples=2, metric='cosine')
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
import torch
import faiss
from sklearn.cluster import DBSCAN
from engine import ProductIntelligenceEngine

def main():
    print("=== Starting Precomputation for Fashion Product Intelligence System ===")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    user_home = os.path.expanduser("~")
    
    # 1. Search for extracted image directory
    possible_roots = [
        os.path.join(user_home, ".cache", "kagglehub", "datasets", "paramaggarwal", "fashion-product-images-small"),
        os.path.join(base_dir, "data"),
        os.path.join(base_dir, "samples")
    ]
    
    images_dir = None
    for root in possible_roots:
        if os.path.exists(root):
            for dirpath, dirnames, filenames in os.walk(root):
                if os.path.basename(dirpath).lower() == "images" and any(f.endswith(".jpg") for f in filenames[:10]):
                    images_dir = dirpath
                    break
        if images_dir:
            break
            
    if not images_dir:
        print("Fashion images directory not found yet. Using samples directory as fallback...")
        images_dir = os.path.join(base_dir, "samples")
        
    print(f"Using images directory: {images_dir}")
    
    engine = ProductIntelligenceEngine(
        data_dir=os.path.join(base_dir, "data"),
        cache_dir=os.path.join(base_dir, "cache")
    )
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Index entire dataset (all 44,072 products)")
    parser.add_argument("--sample", type=int, default=None, help="Sample limit")
    args = parser.parse_args()
    
    max_sample = None if args.all else (args.sample if args.sample else 1000)
    print(f"Target sample size: {'ALL (44,072)' if max_sample is None else max_sample}")
    
    print("Loading catalog dataset...")
    df = engine.load_catalog_data(images_dir=images_dir, max_sample=max_sample)
    print(f"Loaded {len(df)} products with valid images.")
    
    if len(df) == 0:
        print("Warning: 0 products matched. Checking directory contents...")
        if os.path.exists(images_dir):
            sample_files = [f for f in os.listdir(images_dir) if f.endswith(".jpg")]
            print(f"Directory contains {len(sample_files)} jpg files.")
            # Build catalog directly from directory
            records = []
            for f in sample_files[:1000]:
                pid = os.path.splitext(f)[0]
                records.append({
                    "id": pid,
                    "product_type": "Fashion Item",
                    "articleType": "Fashion Item",
                    "masterCategory": "Apparel",
                    "subCategory": "Topwear",
                    "baseColour": "Various",
                    "gender": "Unisex",
                    "usage": "Casual",
                    "productDisplayName": f.replace("_", " ").replace(".jpg", "").title(),
                    "image_path": os.path.join(images_dir, f)
                })
            df = pd.DataFrame(records)
            engine.df_catalog = df
            print(f"Constructed fallback catalog with {len(df)} items.")
            
    print(f"Building FAISS vector index (Computing CLIP embeddings)...")
    start_t = time.time()
    engine.build_or_load_index(force_rebuild=True)
    print(f"FAISS index built with {engine.faiss_index.ntotal} items in {time.time() - start_t:.2f}s")
    
    print("Computing DBSCAN duplicate product clusters...")
    unique_cat = engine.compute_clusters(eps=0.15, min_samples=2)
    print(f"DBSCAN clustering complete:")
    print(f"  - Total Products: {len(engine.df_catalog)}")
    print(f"  - Unique Products: {len(unique_cat)}")
    print(f"  - Duplicate Clusters: {len(engine.df_catalog['cluster_id'].unique()) - (1 if -1 in engine.df_catalog['cluster_id'].values else 0)}")
    
    print("\n=== Precomputation Successful! App cache ready for instant launch ===")

if __name__ == "__main__":
    main()
