"""
Resume Indexing to Full 44,072 Dataset
Continues from checkpoint (e.g. 16,000 items) to 100% completion.
Handles any corrupt/truncated image smoothly.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
import torch
import faiss
from engine import ProductIntelligenceEngine

def safe_open_rgb(path):
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:
        return None

def main():
    print("=== Resuming Indexing for Complete 44,072 Fashion Catalog ===")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    user_home = os.path.expanduser("~")
    
    images_dir = os.path.join(user_home, ".cache", "kagglehub", "datasets", "paramaggarwal", "fashion-product-images-small", "versions", "1", "images")
    if not os.path.exists(images_dir):
        images_dir = os.path.join(base_dir, "data", "images")
    cache_dir = os.path.join(base_dir, "cache")
    
    cache_emb_path = os.path.join(cache_dir, "catalog_embeddings.npy")
    cache_idx_path = os.path.join(cache_dir, "catalog.faiss")
    cache_cat_path = os.path.join(cache_dir, "catalog_metadata.parquet")
    
    engine = ProductIntelligenceEngine(data_dir=os.path.join(base_dir, "data"), cache_dir=cache_dir)
    print("Loading full catalog metadata...")
    df_full = engine.load_catalog_data(images_dir=images_dir, max_sample=None)
    total_target = len(df_full)
    print(f"Total dataset size: {total_target} items.")
    
    existing_embs = []
    existing_meta = None
    start_idx = 0
    
    if os.path.exists(cache_emb_path) and os.path.exists(cache_cat_path):
        loaded_embs = np.load(cache_emb_path)
        loaded_meta = pd.read_parquet(cache_cat_path)
        start_idx = len(loaded_embs)
        existing_embs = list(loaded_embs)
        existing_meta = loaded_meta
        print(f"Found checkpoint: Resuming from item {start_idx}/{total_target} ({start_idx/total_target*100:.1f}%)")
    else:
        print("Starting from scratch...")
        
    batch_size = 64
    checkpoint_interval = 2000
    
    batch_imgs = []
    batch_rows = []
    new_meta_rows = list(existing_meta.to_dict("records")) if existing_meta is not None else []
    
    t_start = time.time()
    
    for i in range(start_idx, total_target):
        row = df_full.iloc[i].to_dict()
        img_p = row["image_path"]
        
        img = safe_open_rgb(img_p)
        if img is not None:
            batch_imgs.append(img)
            batch_rows.append(row)
            
        if len(batch_imgs) >= batch_size:
            try:
                embs = engine.get_image_embeddings_batch(batch_imgs)
                existing_embs.extend(embs)
                new_meta_rows.extend(batch_rows)
            except Exception as e:
                print(f"Batch processing error at index {i}: {e}. Retrying individually...")
                for single_img, single_row in zip(batch_imgs, batch_rows):
                    try:
                        emb = engine.get_image_embedding(single_img)
                        existing_embs.append(emb)
                        new_meta_rows.append(single_row)
                    except Exception as err:
                        print(f"Skipping bad item {single_row['id']}: {err}")
                        
            batch_imgs = []
            batch_rows = []
            
            curr_count = len(existing_embs)
            if curr_count % checkpoint_interval < batch_size:
                pct = curr_count / total_target * 100
                speed = (curr_count - start_idx) / max(time.time() - t_start, 0.1)
                print(f"Checkpoint: {curr_count}/{total_target} ({pct:.1f}%) | Speed: {speed:.1f} img/s")
                
                curr_arr = np.array(existing_embs).astype("float32")
                chk_idx = faiss.IndexFlatIP(curr_arr.shape[1])
                chk_idx.add(curr_arr)
                df_curr = pd.DataFrame(new_meta_rows)
                
                np.save(cache_emb_path, curr_arr)
                faiss.write_index(chk_idx, cache_idx_path)
                df_curr.to_parquet(cache_cat_path)
                
    if batch_imgs:
        try:
            embs = engine.get_image_embeddings_batch(batch_imgs)
            existing_embs.extend(embs)
            new_meta_rows.extend(batch_rows)
        except Exception:
            for single_img, single_row in zip(batch_imgs, batch_rows):
                try:
                    emb = engine.get_image_embedding(single_img)
                    existing_embs.append(emb)
                    new_meta_rows.append(single_row)
                except Exception:
                    pass
                    
    # Final save
    final_arr = np.array(existing_embs).astype("float32")
    final_idx = faiss.IndexFlatIP(final_arr.shape[1])
    final_idx.add(final_arr)
    df_final = pd.DataFrame(new_meta_rows)
    
    np.save(cache_emb_path, final_arr)
    faiss.write_index(final_idx, cache_idx_path)
    df_final.to_parquet(cache_cat_path)
    
    print(f"\n=== Successfully indexed complete catalog: {final_idx.ntotal} items! ===")

if __name__ == "__main__":
    main()
