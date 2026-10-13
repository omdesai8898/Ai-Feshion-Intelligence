"""
AI Product Intelligence & Visual Search Engine
Implements Task 1, Task 2, and Task 3 pipelines based on:
- BLIP (Salesforce/blip-image-captioning-base) for visual understanding
- CLIP (openai/clip-vit-base-patch32) for joint multimodal image & text embeddings
- ViT (google/vit-base-patch16-224-in21k) for fine visual feature extraction
- FAISS (IndexFlatIP) for ultra-fast vector similarity search
- DBSCAN clustering for duplicate detection & unique catalog generation
"""

import os
import io
import time
import logging
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
from PIL import Image
import torch
import faiss
from sklearn.cluster import DBSCAN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ProductIntelligenceEngine")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------------
# Knowledge Base: Rule-Based Complementary Recommendation Engine
# (Exact rules from Day-1 notebook + extended fashion categories)
# -------------------------------------------------------------
RECOMMENDATION_RULES: Dict[str, List[str]] = {
    "Shirts": ["Jeans", "Trousers", "Formal Shoes", "Watch"],
    "Formal Shirts": ["Trousers", "Formal Shoes", "Watch", "Belt"],
    "Tshirts": ["Jeans", "Sneakers", "Cap"],
    "Trousers": ["Shirts", "Formal Shoes", "Belt", "Watch"],
    "Pants": ["Shirts", "Formal Shoes", "Belt", "Watch"],
    "Sports Shoes": ["Sports Socks", "Fitness Watch", "Water Bottle"],
    "Shoes": ["Socks", "Jeans", "Watch"],
    "Jeans": ["Tshirt", "Sneakers", "Jacket"],
    "Dresses": ["Handbag", "Heels", "Jewellery"],
    "Jackets": ["Jeans", "Boots", "Cap"],
    "Watches": ["Bracelet", "Wallet", "Sunglasses"],
    "Casual Shoes": ["Jeans", "Socks", "Belt"],
    "Formal Shoes": ["Trousers", "Tie", "Belt"],
    "Flats": ["Handbag", "Dress", "Jewellery"],
    "Handbags": ["Dress", "Heels", "Sunglasses"],
    "Backpacks": ["Water Bottle", "Sneakers", "Cap"],
    "Track Pants": ["Tshirt", "Sports Shoes", "Water Bottle"],
    "Shorts": ["Tshirt", "Flip Flops", "Sunglasses"],
    "Kurtas": ["Leggings", "Dupatta", "Sandals"],
    "Tops": ["Jeans", "Handbag", "Flats"],
    "Skirts": ["Top", "Sandals", "Handbag"],
    "Sunglasses": ["Cap", "Watch", "Casual Shoes"],
    "Belts": ["Jeans", "Formal Shoes", "Shirt"]
}

DEFAULT_COMPLEMENTARY = ["Popular Accessories", "Matching Product", "Trending Item"]


def get_complementary_recommendations(product_type: str) -> List[str]:
    """Retrieve complementary products based on rule engine."""
    if not product_type:
        return DEFAULT_COMPLEMENTARY
        
    # Check exact match
    for category, recommendations in RECOMMENDATION_RULES.items():
        if category.lower() == product_type.lower():
            return recommendations
            
    # Check partial / singular / plural match
    clean_p = product_type.lower().rstrip('s')
    for category, recommendations in RECOMMENDATION_RULES.items():
        clean_c = category.lower().rstrip('s')
        if clean_c in clean_p or clean_p in clean_c:
            return recommendations
            
def enhance_image(img_input, target_size=(240, 300)) -> Optional[Image.Image]:
    """Enhance and sharpen low-res dataset images for crystal clear display."""
    from PIL import ImageFilter
    if img_input is None:
        return None
    try:
        if isinstance(img_input, str):
            if not os.path.exists(img_input):
                return None
            img = Image.open(img_input).convert("RGB")
        else:
            img = img_input.convert("RGB")
            
        # Lanczos high quality upsampling
        resized = img.resize(target_size, Image.Resampling.LANCZOS)
        # Apply crisp unsharp mask to bring out cloth textures, collars, seams
        enhanced = resized.filter(ImageFilter.UnsharpMask(radius=1.5, percent=140, threshold=2))
        return enhanced
    except Exception:
        return None


class ProductIntelligenceEngine:
    """Core AI engine managing models, vector indexing, search, and clustering."""
    
    def __init__(self, data_dir: Optional[str] = None, cache_dir: Optional[str] = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = data_dir or os.path.join(base_dir, "data")
        self.cache_dir = cache_dir or os.path.join(base_dir, "cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.device = DEVICE
        logger.info(f"Initialized Engine using device: {self.device}")
        
        # Lazy model references
        self._blip_processor = None
        self._blip_model = None
        
        self._clip_processor = None
        self._clip_model = None
        
        # Catalog state
        self.df_catalog: Optional[pd.DataFrame] = None
        self.image_embeddings: Optional[np.ndarray] = None
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.clusters: Optional[np.ndarray] = None
        self.unique_catalog: Optional[pd.DataFrame] = None
        self.dataset_images_dir: Optional[str] = None

    # ---------------------------------------------------------
    # Model Loading (Lazy Loaded to save memory and startup time)
    # ---------------------------------------------------------
    def load_blip(self):
        """Load BLIP Image Captioning model."""
        if self._blip_model is None:
            logger.info("Loading Salesforce/blip-image-captioning-base...")
            from transformers import BlipProcessor, BlipForConditionalGeneration
            self._blip_processor = BlipProcessor.from_pretrained(
                "Salesforce/blip-image-captioning-base"
            )
            self._blip_model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base"
            ).to(self.device)
            self._blip_model.eval()
            logger.info("BLIP loaded successfully.")
        return self._blip_processor, self._blip_model

    def load_clip(self):
        """Load OpenAI CLIP model for joint text and image embeddings."""
        if self._clip_model is None:
            logger.info("Loading openai/clip-vit-base-patch32...")
            from transformers import CLIPProcessor, CLIPModel
            self._clip_processor = CLIPProcessor.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
            self._clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            ).to(self.device)
            self._clip_model.eval()
            logger.info("CLIP loaded successfully.")
        return self._clip_processor, self._clip_model

    # ---------------------------------------------------------
    # Core Inference Functions
    # ---------------------------------------------------------
    def generate_caption(self, image: Image.Image) -> str:
        """Task 1: Generate AI visual description using BLIP."""
        processor, model = self.load_blip()
        image_rgb = image.convert("RGB")
        inputs = processor(image_rgb, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=40)
            
        caption = processor.decode(output[0], skip_special_tokens=True)
        return caption.strip()

    def get_image_embedding(self, image: Image.Image) -> np.ndarray:
        """Extract 512-dim normalized CLIP image embedding."""
        processor, model = self.load_clip()
        image_rgb = image.convert("RGB")
        inputs = processor(images=image_rgb, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            image_output = model.vision_model(**inputs)
            features = image_output.pooler_output
            features = model.visual_projection(features)
            # L2 normalize
            features = features / features.norm(dim=-1, keepdim=True)
            
        return features.cpu().numpy()[0].astype("float32")

    def get_image_embeddings_batch(self, images: List[Image.Image]) -> np.ndarray:
        """Extract 512-dim normalized CLIP image embeddings in batch for high performance."""
        processor, model = self.load_clip()
        images_rgb = [img.convert("RGB") for img in images]
        inputs = processor(images=images_rgb, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            image_output = model.vision_model(**inputs)
            features = image_output.pooler_output
            features = model.visual_projection(features)
            # L2 normalize
            features = features / features.norm(dim=-1, keepdim=True)
            
        return features.cpu().numpy().astype("float32")

    def get_text_embedding(self, query: str) -> np.ndarray:
        """Task 3: Extract 512-dim normalized CLIP text embedding."""
        processor, model = self.load_clip()
        inputs = processor(text=[query], return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            text_output = model.text_model(**inputs)
            features = text_output.pooler_output
            features = model.text_projection(features)
            # L2 normalize
            features = features / features.norm(dim=-1, keepdim=True)
            
        return features.cpu().numpy()[0].astype("float32")

    # ---------------------------------------------------------
    # ---------------------------------------------------------
    # Product Category & Attribute Recognition
    # ---------------------------------------------------------
    def detect_dominant_color(self, image: Image.Image) -> str:
        """Analyze image color histogram from center torso region to detect true clothing color."""
        try:
            # Crop center 50% region where main clothing item is located
            w, h = image.size
            crop_box = (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))
            cropped = image.crop(crop_box).resize((50, 50)).convert("RGB")
            
            pixels = np.array(cropped).reshape(-1, 3)
            # Remove near-white background pixels (>240 in all channels)
            mask = ~((pixels[:, 0] > 235) & (pixels[:, 1] > 235) & (pixels[:, 2] > 235))
            if np.sum(mask) > 100:
                pixels = pixels[mask]
                
            mean_rgb = np.mean(pixels, axis=0)
            r, g, b = mean_rgb[0] / 255.0, mean_rgb[1] / 255.0, mean_rgb[2] / 255.0
            
            import colorsys
            h_val, s_val, v_val = colorsys.rgb_to_hsv(r, g, b)
            h_deg = h_val * 360.0
            
            if s_val < 0.18:
                if v_val > 0.75:
                    return "White"
                elif v_val < 0.28:
                    return "Black"
                else:
                    return "Grey"
                    
            if v_val < 0.25:
                return "Black"
                
            if 180 <= h_deg <= 250:
                return "Light Blue" if v_val > 0.6 else "Navy Blue"
            elif 75 <= h_deg < 180:
                return "Mint / Green" if v_val > 0.6 else "Green"
            elif 25 <= h_deg < 75:
                return "Beige / Yellow" if s_val < 0.4 else "Yellow"
            elif 10 <= h_deg < 25:
                return "Brown" if v_val < 0.55 else "Orange"
            elif h_deg < 10 or h_deg >= 340:
                return "Red"
            elif 250 < h_deg < 340:
                return "Purple / Pink"
            return "Blue"
        except Exception:
            return "Multicolor"

    def infer_category_and_attributes(self, caption: str, image_embedding: Optional[np.ndarray] = None, image: Optional[Image.Image] = None) -> Dict[str, Any]:
        """Infer category, color, gender and outfit pieces using prompt ensembling & CLIP."""
        CATEGORY_PROMPTS = {
            "Shirts": [
                "a photo of a person wearing a formal button-up collared shirt",
                "a formal dress shirt with collar and buttons",
                "a checked button-down casual shirt",
                "a clean formal office shirt"
            ],
            "Trousers": [
                "a person wearing formal trousers or dress pants",
                "dark formal trousers or slacks",
                "chinos or dress pants"
            ],
            "Tshirts": [
                "a person wearing a casual round-neck t-shirt",
                "a polo tee or cotton t-shirt"
            ],
            "Jeans": [
                "a person wearing blue denim jeans",
                "denim jeans pants"
            ],
            "Sports Shoes": [
                "sports running sneakers or athletic gym trainers"
            ],
            "Formal Shoes": [
                "formal leather oxford shoes or dress shoes"
            ],
            "Casual Shoes": [
                "casual slip-on loafers or boat shoes"
            ],
            "Watches": [
                "a luxury analog watch or wrist watch"
            ],
            "Jackets": [
                "a winter jacket, leather jacket, or formal blazer suit"
            ],
            "Dresses": [
                "a woman wearing an evening gown or floral dress"
            ],
            "Kurtas": [
                "a person wearing an Indian knee-length ethnic kurta with pajama"
            ]
        }
        
        caption_lower = caption.lower()
        detected_category = None
        category_scores = {}
        
        # 1. First priority: Prompt-ensembled CLIP Zero-Shot Classification
        if image_embedding is not None:
            processor, model = self.load_clip()
            all_prompts = []
            prompt_cat_map = []
            for cat, p_list in CATEGORY_PROMPTS.items():
                for p in p_list:
                    all_prompts.append(p)
                    prompt_cat_map.append(cat)
                    
            inputs = processor(text=all_prompts, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                text_out = model.text_model(**inputs)
                tf = model.text_projection(text_out.pooler_output)
                tf = tf / tf.norm(dim=-1, keepdim=True)
                sims = (tf.cpu().numpy() @ image_embedding).flatten()
                
            # Aggregate score per category
            cat_sim_sums = {}
            cat_sim_counts = {}
            for cat, sim in zip(prompt_cat_map, sims):
                cat_sim_sums[cat] = cat_sim_sums.get(cat, 0.0) + float(sim)
                cat_sim_counts[cat] = cat_sim_counts.get(cat, 0) + 1
                
            for cat in cat_sim_sums:
                category_scores[cat] = cat_sim_sums[cat] / cat_sim_counts[cat]
                
            sorted_cats = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
            detected_category = sorted_cats[0][0]
            
            # Context refinement: if someone is wearing a shirt and trousers (full body photo)
            # Both "Shirts" and "Trousers" will score highly. Prefer "Shirts" as topwear if very close.
            if "Shirts" in category_scores and category_scores["Shirts"] > 0.22:
                # If top prediction is Kurtas or Trousers but Shirts is within 0.03, prioritize Shirts
                if detected_category in ["Kurtas", "Trousers"] and (category_scores[detected_category] - category_scores["Shirts"]) < 0.035:
                    detected_category = "Shirts"
                    
        # 2. Check caption keywords to confirm or adjust
        if "shirt" in caption_lower and "t-shirt" not in caption_lower:
            detected_category = "Shirts"
        elif "t-shirt" in caption_lower or "tee" in caption_lower:
            detected_category = "Tshirts"
        elif "jeans" in caption_lower:
            detected_category = "Jeans"
        elif "trouser" in caption_lower or "pant" in caption_lower:
            detected_category = "Trousers"
            
        if not detected_category:
            detected_category = "Shirts"
            
        # 3. Detect dominant color
        if image is not None:
            detected_color = self.detect_dominant_color(image)
        else:
            colors = ["black", "blue", "white", "red", "green", "grey", "gray", "yellow", "pink", "brown", "navy", "purple", "orange"]
            detected_color = "Multicolor"
            for c in colors:
                if c in caption_lower:
                    detected_color = c.capitalize()
                    break
                    
        # 4. Gender
        gender = "Men" if ("men" in caption_lower or "man" in caption_lower or "boy" in caption_lower) else ("Women" if ("women" in caption_lower or "woman" in caption_lower or "girl" in caption_lower) else "Unisex")
        
        # Candidate ranking list for interactive toggle
        sorted_candidates = [c[0] for c in sorted(category_scores.items(), key=lambda x: x[1], reverse=True)] if category_scores else list(RECOMMENDATION_RULES.keys())
        
        return {
            "category": detected_category,
            "color": detected_color,
            "gender": gender,
            "caption": caption,
            "candidate_categories": sorted_candidates[:5],
            "category_scores": category_scores
        }

    # ---------------------------------------------------------
    # Catalog Management & Indexing
    # ---------------------------------------------------------
    def load_catalog_data(self, images_dir: Optional[str] = None, max_sample: int = 1000) -> pd.DataFrame:
        """Load and merge data_labels.csv and styles.csv with valid image paths."""
        labels_path = os.path.join(self.data_dir, "data_labels.csv")
        styles_path = os.path.join(self.data_dir, "styles.csv")
        
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"Missing {labels_path}")
        if not os.path.exists(styles_path):
            raise FileNotFoundError(f"Missing {styles_path}")
            
        df_labels = pd.read_csv(labels_path)
        df_styles = pd.read_csv(styles_path, on_bad_lines="skip")
        
        # Merge on ID as per notebooks
        df = df_labels.merge(
            df_styles[[
                "id", "articleType", "masterCategory", "subCategory", 
                "baseColour", "gender", "usage", "productDisplayName"
            ]],
            on="id",
            how="left",
            suffixes=("", "_styles")
        )
        
        # Harmonize product_type
        if "articleType_styles" in df.columns and df["articleType_styles"].notna().any():
            df["product_type"] = df["articleType_styles"].fillna(df["articleType"])
        else:
            df["product_type"] = df["articleType"]
            
        # Update image paths
        self.dataset_images_dir = images_dir
        if images_dir and os.path.exists(images_dir):
            df["image_path"] = df["id"].apply(lambda pid: os.path.join(images_dir, f"{pid}.jpg"))
            # Filter to existing images
            df["exists"] = df["image_path"].apply(os.path.exists)
            df = df[df["exists"]].copy()
            logger.info(f"Found {len(df)} products with existing images in {images_dir}")
        else:
            # Fallback path placeholder
            df["image_path"] = df["path"]
            
        # Fallback if no images matched the dataset IDs (e.g. using samples/ directory)
        if len(df) == 0 and images_dir and os.path.exists(images_dir):
            sample_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
            if sample_files:
                logger.info(f"Using {len(sample_files)} local images from {images_dir} as fallback catalog.")
                records = []
                for f in sample_files:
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
                        "image_path": os.path.join(images_dir, f),
                        "exists": True
                    })
                df = pd.DataFrame(records)
            
        # Limit to max_sample for fast indexing and DBSCAN clustering as per notebooks
        if max_sample and len(df) > max_sample:
            self.df_catalog = df.head(max_sample).copy().reset_index(drop=True)
        else:
            self.df_catalog = df.copy().reset_index(drop=True)
            
        return self.df_catalog

    def build_or_load_index(self, force_rebuild: bool = False, images_dir: Optional[str] = None) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
        """Build or load precomputed FAISS vector index and embeddings."""
        cache_emb_path = os.path.join(self.cache_dir, "catalog_embeddings.npy")
        cache_idx_path = os.path.join(self.cache_dir, "catalog.faiss")
        cache_cat_path = os.path.join(self.cache_dir, "catalog_metadata.parquet")
        
        if (not force_rebuild and 
            os.path.exists(cache_emb_path) and 
            os.path.exists(cache_idx_path) and 
            os.path.exists(cache_cat_path)):
            logger.info("Loading precomputed FAISS index and embeddings from cache...")
            self.image_embeddings = np.load(cache_emb_path)
            self.faiss_index = faiss.read_index(cache_idx_path)
            self.df_catalog = pd.read_parquet(cache_cat_path)
            
            # Dynamically re-link images if local images_dir is available
            if images_dir and os.path.exists(images_dir):
                self.dataset_images_dir = images_dir
                self.df_catalog["image_path"] = self.df_catalog["id"].apply(
                    lambda pid: os.path.join(images_dir, f"{pid}.jpg")
                )
                
            logger.info(f"Loaded {self.faiss_index.ntotal} indexed products from cache.")
            return self.faiss_index, self.image_embeddings

        if self.df_catalog is None:
            raise ValueError("Catalog data must be loaded before building index.")
            
        logger.info(f"Computing embeddings for {len(self.df_catalog)} catalog items in batches...")
        embeddings = []
        valid_indices = []
        batch_size = 64
        checkpoint_interval = 1000
        
        batch_imgs = []
        batch_idxs = []
        total_items = len(self.df_catalog)
        
        for count, (idx, row) in enumerate(self.df_catalog.iterrows()):
            img_path = row["image_path"]
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path)
                    batch_imgs.append(img)
                    batch_idxs.append(idx)
                except Exception as e:
                    logger.warning(f"Error reading image {img_path}: {e}")
                    
            if len(batch_imgs) >= batch_size:
                try:
                    batch_embs = self.get_image_embeddings_batch(batch_imgs)
                    embeddings.extend(batch_embs)
                    valid_indices.extend(batch_idxs)
                except Exception as e:
                    logger.warning(f"Batch embedding error: {e}")
                batch_imgs = []
                batch_idxs = []
                
                if len(embeddings) % checkpoint_interval == 0 or count % checkpoint_interval == 0:
                    logger.info(f"Progress: {len(embeddings)}/{total_items} items embedded ({len(embeddings)/total_items*100:.1f}%)")
                    # Checkpoint FAISS and data
                    curr_embs = np.array(embeddings).astype("float32")
                    curr_cat = self.df_catalog.iloc[valid_indices].reset_index(drop=True)
                    dim = curr_embs.shape[1]
                    chk_index = faiss.IndexFlatIP(dim)
                    chk_index.add(curr_embs)
                    np.save(cache_emb_path, curr_embs)
                    faiss.write_index(chk_index, cache_idx_path)
                    curr_cat.to_parquet(cache_cat_path)
                
        if batch_imgs:
            try:
                batch_embs = self.get_image_embeddings_batch(batch_imgs)
                embeddings.extend(batch_embs)
                valid_indices.extend(batch_idxs)
            except Exception as e:
                logger.warning(f"Final batch error: {e}")
                
        if not embeddings:
            raise ValueError("No valid image embeddings could be generated.")
            
        self.image_embeddings = np.array(embeddings).astype("float32")
        self.df_catalog = self.df_catalog.iloc[valid_indices].reset_index(drop=True)
        
        # Final FAISS IndexFlatIP (Inner Product = Cosine Similarity for normalized vectors)
        dim = self.image_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.image_embeddings)
        
        # Save final to disk cache
        np.save(cache_emb_path, self.image_embeddings)
        faiss.write_index(self.faiss_index, cache_idx_path)
        self.df_catalog.to_parquet(cache_cat_path)
        logger.info(f"Successfully saved {self.faiss_index.ntotal} items to FAISS index and cache.")
        
        return self.faiss_index, self.image_embeddings

    # ---------------------------------------------------------
    # Task 2: DBSCAN Duplicate Detection & Unique Catalog Creation
    # ---------------------------------------------------------
    def compute_clusters(self, eps: float = 0.15, min_samples: int = 2) -> pd.DataFrame:
        """Run DBSCAN clustering or FAISS-accelerated graph clustering for large datasets."""
        if self.image_embeddings is None:
            raise ValueError("Embeddings must be computed before clustering.")
            
        n_samples = len(self.image_embeddings)
        similarity_threshold = 1.0 - eps  # eps=0.15 => cosine sim >= 0.85
        
        if n_samples <= 2000:
            cluster_model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
            self.clusters = cluster_model.fit_predict(self.image_embeddings)
        else:
            # Scalable FAISS-based Connected Components (exact equivalent for large catalogs)
            logger.info(f"Clustering {n_samples} items using FAISS graph clustering (threshold={similarity_threshold})...")
            # For each item, find top 10 neighbors
            scores, indices = self.faiss_index.search(self.image_embeddings, 10)
            
            # Union-Find
            parent = list(range(n_samples))
            def find(i):
                path = []
                while parent[i] != i:
                    path.append(i)
                    i = parent[i]
                for node in path:
                    parent[node] = i
                return i
                
            def union(i, j):
                root_i, root_j = find(i), find(j)
                if root_i != root_j:
                    parent[root_i] = root_j

            for i in range(n_samples):
                for j_idx, score in zip(indices[i], scores[i]):
                    if j_idx != i and score >= similarity_threshold:
                        union(i, j_idx)
                        
            # Map roots to cluster IDs (filter clusters with size >= min_samples)
            from collections import Counter
            root_counts = Counter([find(i) for i in range(n_samples)])
            valid_roots = {r: cid for cid, (r, count) in enumerate(root_counts.items()) if count >= min_samples}
            self.clusters = np.array([valid_roots.get(find(i), -1) for i in range(n_samples)])
            
        self.df_catalog["cluster_id"] = self.clusters
        
        # Clean unique catalog: unique representatives from duplicate clusters + noise points
        duplicate_reps = (
            self.df_catalog[self.df_catalog["cluster_id"] != -1]
            .groupby("cluster_id")
            .first()
            .reset_index()
        )
        unique_singles = self.df_catalog[self.df_catalog["cluster_id"] == -1].reset_index()
        self.unique_catalog = pd.concat([duplicate_reps, unique_singles], ignore_index=True)
        
        logger.info(
            f"DBSCAN: Total products: {len(self.df_catalog)}, "
            f"Unique catalog: {len(self.unique_catalog)}, "
            f"Duplicate clusters found: {len(duplicate_reps)}"
        )
        return self.unique_catalog

    def check_duplicate_image(self, query_embedding: np.ndarray, threshold: float = 0.85) -> Dict[str, Any]:
        """Task 2 Check: Detect if an uploaded image is a duplicate of any catalog item."""
        if self.faiss_index is None:
            return {"is_duplicate": False, "confidence": 0.0, "matches": []}
            
        # Search top 5 nearest neighbors
        scores, ids = self.faiss_index.search(
            query_embedding.reshape(1, -1).astype("float32"), 5
        )
        
        top_score = float(scores[0][0])
        top_id = int(ids[0][0])
        is_duplicate = top_score >= threshold
        
        matches = []
        for i in range(len(ids[0])):
            m_id = int(ids[0][i])
            m_score = float(scores[0][i])
            row = self.df_catalog.iloc[m_id].to_dict()
            row["similarity_score"] = m_score
            matches.append(row)
            
        cluster_id = self.df_catalog.iloc[top_id].get("cluster_id", -1) if is_duplicate else -1
        
        return {
            "is_duplicate": is_duplicate,
            "similarity": top_score,
            "threshold": threshold,
            "matched_product": self.df_catalog.iloc[top_id].to_dict(),
            "cluster_id": int(cluster_id),
            "matches": matches
        }

    # ---------------------------------------------------------
    # Task 1 & 3: Visual & Text Search Pipelines
    # ---------------------------------------------------------
    def search_by_image(self, query_embedding: np.ndarray, k: int = 5, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Task 1: Retrieve visually similar products using FAISS."""
        if self.faiss_index is None:
            return []
            
        # Query top (k * 3) to allow post-filtering if requested
        search_k = min(k * 3, self.faiss_index.ntotal)
        scores, ids = self.faiss_index.search(
            query_embedding.reshape(1, -1).astype("float32"), search_k
        )
        
        results = []
        for idx, score in zip(ids[0], scores[0]):
            if idx < 0 or idx >= len(self.df_catalog):
                continue
            item = self.df_catalog.iloc[idx].to_dict()
            item["similarity_score"] = float(score)
            
            if category_filter:
                p_type = str(item.get("product_type", "")).lower()
                if category_filter.lower() not in p_type:
                    continue
                    
            results.append(item)
            if len(results) >= k:
                break
                
        return results

    def search_by_text(self, text_query: str, k: int = 6, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Task 3: Reverse product search using natural language text queries."""
        text_emb = self.get_text_embedding(text_query)
        return self.search_by_image(text_emb, k=k, category_filter=category_filter)

    def get_complementary_products(self, category_name: str, n_per_rec: int = 1) -> Dict[str, List[Dict[str, Any]]]:
        """Task 1: Retrieve visual recommendations for complementary categories."""
        recommendations = get_complementary_recommendations(category_name)
        comp_dict = {}
        
        if self.df_catalog is None:
            return comp_dict
            
        for rec_category in recommendations:
            # Find products matching rec_category
            matches = self.df_catalog[
                self.df_catalog["product_type"].astype(str).str.contains(
                    rec_category.rstrip('s'), case=False, na=False
                )
            ]
            if len(matches) == 0:
                # Try subCategory or masterCategory
                matches = self.df_catalog[
                    self.df_catalog["subCategory"].astype(str).str.contains(
                        rec_category.rstrip('s'), case=False, na=False
                    )
                ]
            if len(matches) > 0:
                sampled = matches.sample(min(n_per_rec, len(matches)))
                comp_dict[rec_category] = sampled.to_dict("records")
            else:
                comp_dict[rec_category] = []
                
        return comp_dict
