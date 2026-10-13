import os
import io
import time
import base64
import pandas as pd
import numpy as np
from PIL import Image
import streamlit as st

# Import our AI Product Intelligence Engine & helpers
from engine import (
    ProductIntelligenceEngine,
    RECOMMENDATION_RULES,
    get_complementary_recommendations,
    enhance_image,
    DEVICE
)

# -----------------------------------------------------------------------------
# Page Configuration & Modern Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fashion AI - Product Intelligence & Search Suite",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(20, 24, 38, 1) 0%, rgba(13, 16, 27, 1) 90.2%);
        color: #f1f5f9;
    }
    
    /* Header Container */
    .hero-banner {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .hero-sub {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-bottom: 12px;
    }
    
    /* Model Badges */
    .badge-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 10px;
    }
    
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    
    .badge-blip { background: rgba(59, 130, 246, 0.2); color: #93c5fd; border: 1px solid rgba(59, 130, 246, 0.4); }
    .badge-clip { background: rgba(168, 85, 247, 0.2); color: #d8b4fe; border: 1px solid rgba(168, 85, 247, 0.4); }
    .badge-faiss { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-dbscan { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.4); }
    
    /* Card Containers */
    .glass-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 18px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    
    .card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Product Result Card */
    .product-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        padding: 12px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    .product-card:hover {
        transform: translateY(-4px);
        border-color: rgba(99, 102, 241, 0.6);
    }
    
    .product-card img {
        background: #ffffff;
        border-radius: 8px;
        padding: 6px;
        image-rendering: -webkit-optimize-contrast;
        image-rendering: crisp-edges;
        max-height: 220px;
        object-fit: contain;
    }
    
    .product-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #f8fafc;
        margin-top: 10px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    
    .product-category {
        font-size: 0.78rem;
        color: #94a3b8;
    }
    
    .similarity-pill {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 8px;
    }
    .sim-high { background: rgba(16, 185, 129, 0.25); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .sim-mid { background: rgba(59, 130, 246, 0.25); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }
    
    /* Duplicate Badge */
    .dup-alert {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #fca5a5;
        padding: 12px 16px;
        border-radius: 10px;
        margin: 10px 0;
        font-weight: 600;
    }
    .unique-alert {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #86efac;
        padding: 12px 16px;
        border-radius: 10px;
        margin: 10px 0;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")

CATEGORY_SAMPLE_MAP = {
    "dress": "dress_red_elegant.jpg",
    "kurta": "dress_red_elegant.jpg",
    "gown": "dress_red_elegant.jpg",
    "saree": "dress_red_elegant.jpg",
    "shirt": "shirt_blue_casual.jpg",
    "top": "shirt_blue_casual.jpg",
    "tshirt": "tshirt_white.jpg",
    "t-shirt": "tshirt_white.jpg",
    "jean": "jeans_blue_denim.jpg",
    "trouser": "jeans_blue_denim.jpg",
    "pant": "jeans_blue_denim.jpg",
    "track": "jeans_blue_denim.jpg",
    "shoe": "shoes_sports_sneaker.jpg",
    "sneaker": "shoes_sports_sneaker.jpg",
    "heel": "shoes_sports_sneaker.jpg",
    "flat": "shoes_sports_sneaker.jpg",
    "sandal": "shoes_sports_sneaker.jpg",
    "flip": "shoes_sports_sneaker.jpg",
    "watch": "watch_luxury.jpg",
    "jacket": "jacket_leather.jpg",
    "blazer": "jacket_leather.jpg",
    "coat": "jacket_leather.jpg",
    "sweater": "jacket_leather.jpg",
    "bag": "handbag_leather.jpg",
    "handbag": "handbag_leather.jpg",
    "clutch": "handbag_leather.jpg",
    "backpack": "handbag_leather.jpg",
    "wallet": "handbag_leather.jpg",
    "cap": "cap_baseball.jpg",
    "hat": "cap_baseball.jpg",
    "sunglass": "sunglasses_black.jpg",
    "eyewear": "sunglasses_black.jpg",
}

def get_product_display_image(img_path: Optional[str] = None, product_type: str = "", target_size=(240, 300)):
    """Return enhanced image if path exists, or fallback to curated sample image for category."""
    if img_path and os.path.exists(img_path):
        enhanced = enhance_image(img_path, target_size=target_size)
        return (enhanced or img_path), True
        
    # Fallback to category sample from samples/
    p_lower = (product_type or "").lower()
    for key, filename in CATEGORY_SAMPLE_MAP.items():
        if key in p_lower:
            sample_p = os.path.join(SAMPLES_DIR, filename)
            if os.path.exists(sample_p):
                enhanced_sample = enhance_image(sample_p, target_size=target_size)
                return (enhanced_sample or sample_p), False
                
    # Generic fallback sample
    default_sample = os.path.join(SAMPLES_DIR, "shirt_blue_casual.jpg")
    if os.path.exists(default_sample):
        return (enhance_image(default_sample, target_size=target_size) or default_sample), False
        
    return None, False

# -----------------------------------------------------------------------------
# Dataset & Model Initialization (Cached via st.cache_resource)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing AI Engine & Loading Knowledge Base...")
def get_engine():
    engine = ProductIntelligenceEngine(
        data_dir=DATA_DIR,
        cache_dir=CACHE_DIR
    )
    
    # Check for downloaded dataset across environments
    user_home = os.path.expanduser("~")
    possible_dirs = [
        os.path.join(user_home, ".cache", "kagglehub", "datasets", "paramaggarwal", "fashion-product-images-small", "versions", "1", "images"),
        os.path.join(user_home, ".cache", "kagglehub", "datasets", "paramaggarwal", "fashion-product-images-small", "versions", "1", "myntradataset", "images"),
        os.path.join(DATA_DIR, "images")
    ]
    active_img_dir = None
    for d in possible_dirs:
        if os.path.exists(d):
            # Check if directory actually has .jpg files
            jpg_files = [f for f in os.listdir(d)[:10] if f.lower().endswith(".jpg")]
            if jpg_files:
                active_img_dir = d
                break
            
    # Load index from cache first (loads all 18,048 precomputed items instantly)
    try:
        engine.build_or_load_index(force_rebuild=False, images_dir=active_img_dir)
        engine.compute_clusters(eps=0.15, min_samples=2)
    except Exception as e:
        # Fallback to load raw data or samples if cache is absent
        try:
            fallback_img_dir = active_img_dir or SAMPLES_DIR
            engine.load_catalog_data(images_dir=fallback_img_dir, max_sample=None)
            engine.build_or_load_index(force_rebuild=False, images_dir=fallback_img_dir)
            engine.compute_clusters(eps=0.15, min_samples=2)
        except Exception as err:
            st.warning(f"Note on catalog loading: {err}")
            
    return engine

engine = get_engine()

# -----------------------------------------------------------------------------
# Top Hero Banner
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">👗 AI Fashion Intelligence & Visual Search Suite</div>
    <div class="hero-sub">
        End-to-End Multimodal Vision AI for E-Commerce: Live Camera Analysis, Category Intelligence, Reverse Vector Search, and Catalog Deduplication.
    </div>
    <div class="badge-container">
        <span class="badge badge-blip">Task 1: BLIP Captioning & Category Logic</span>
        <span class="badge badge-clip">Task 3: CLIP Multimodal Vector Search</span>
        <span class="badge badge-faiss">FAISS IndexFlatIP (Sub-ms Retrieval)</span>
        <span class="badge badge-dbscan">Task 2: DBSCAN Duplicate Clustering</span>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Sidebar Navigation & Settings
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1445205170230-053b83016050?w=600&auto=format&fit=crop&q=80", use_container_width=True)
    st.title("Navigation & Controls")
    
    selected_mode = st.radio(
        "Select Application Mode:",
        [
            "📸 Live Camera & Gallery Analyzer",
            "🔍 Reverse Product Search (Text to Product)",
            "🗂️ Unique Catalog & Duplicate Cleaner",
            "📑 Project Architecture & Reports"
        ],
        index=0
    )
    
    st.divider()
    st.markdown("### ⚙️ System Diagnostics")
    st.info(f"**Compute Device:** `{DEVICE.upper()}`")
    
    indexed_count = engine.faiss_index.ntotal if engine.faiss_index is not None else 0
    st.metric("Indexed Products", f"{indexed_count:,}")
    
    if engine.unique_catalog is not None:
        st.metric("Unique Catalog Items", f"{len(engine.unique_catalog):,}")
        
    # Check if real 44k dataset images exist locally
    has_full_images = False
    if engine.df_catalog is not None and "image_path" in engine.df_catalog.columns:
        for p in engine.df_catalog["image_path"].head(10):
            if p and os.path.exists(p):
                has_full_images = True
                break
                
    if has_full_images:
        st.success("🖼️ Full Product Images: Connected")
    else:
        st.info("🖼️ Display: Curated Sample Visuals")
        st.caption("Full 44k dataset (~600MB) not downloaded yet.")
        if st.button("📥 Download Full Images (KaggleHub)", use_container_width=True):
            with st.spinner("Downloading 44k fashion images via kagglehub... Please wait..."):
                try:
                    import kagglehub
                    dl_path = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
                    st.success("Downloaded successfully! Reloading...")
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Download error: {e}")
    
    if st.button("🔄 Reload Index / Refresh Cache", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()
        
    st.divider()
    st.caption("Developed for CV OEP Project based on Tasks 1, 2, and 3.")

# -----------------------------------------------------------------------------
# MODE 1: Live Camera & Gallery Analyzer (Tasks 1 & 2)
# -----------------------------------------------------------------------------
if selected_mode == "📸 Live Camera & Gallery Analyzer":
    st.markdown("### 📸 Live Image Analysis (Camera & Gallery)")
    st.caption("Capture from webcam or upload from gallery to trigger BLIP Captioning, Category Recognition, Similar Products, Complementary Recommendations, and Duplicate Checks.")
    
    input_source = st.radio(
        "Choose Image Source:",
        ["📷 Live Camera Capture", "🖼️ Upload from Gallery", "🛍️ Choose Sample Product"],
        horizontal=True
    )
    
    input_image = None
    input_name = "User Input"
    
    if input_source == "📷 Live Camera Capture":
        cam_photo = st.camera_input("Take a photo of a fashion product or outfit:")
        if cam_photo is not None:
            input_image = Image.open(cam_photo)
            input_name = "Camera Snapshot"
            
    elif input_source == "🖼️ Upload from Gallery":
        uploaded_file = st.file_uploader(
            "Upload an image from your device:",
            type=["jpg", "jpeg", "png", "webp"]
        )
        if uploaded_file is not None:
            input_image = Image.open(uploaded_file)
            input_name = uploaded_file.name
            
    elif input_source == "🛍️ Choose Sample Product":
        samples_dir = SAMPLES_DIR
        sample_files = [f for f in os.listdir(samples_dir) if f.endswith(('.jpg', '.png'))] if os.path.exists(samples_dir) else []
        
        if sample_files:
            chosen_sample = st.selectbox(
                "Pick a curated fashion sample:",
                sample_files,
                format_func=lambda s: s.replace("_", " ").replace(".jpg", "").title()
            )
            sample_path = os.path.join(samples_dir, chosen_sample)
            input_image = Image.open(sample_path)
            input_name = chosen_sample.replace("_", " ").replace(".jpg", "").title()
            
    # Process Image if available
    if input_image is not None:
        st.markdown("---")
        
        col_img, col_info = st.columns([1, 2])
        
        with col_img:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(f'<div class="card-title">🔍 Input Image ({input_name})</div>', unsafe_allow_html=True)
            st.image(input_image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_info:
            with st.spinner("🤖 BLIP & CLIP are analyzing product visual semantics..."):
                caption = engine.generate_caption(input_image)
                embedding = engine.get_image_embedding(input_image)
                attrs = engine.infer_category_and_attributes(caption, embedding, image=input_image)
                
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title">🧠 AI Product Understanding (BLIP & CLIP)</div>', unsafe_allow_html=True)
            
            st.markdown(f"**Visual Caption:** *\"{attrs['caption']}\"*")
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Primary Detection", attrs['category'])
            with c2:
                st.metric("Detected Color", attrs['color'])
            with c3:
                st.metric("Target Segment", attrs['gender'])
                
            # Category Selection / Focus Override for Outfits
            st.markdown("---")
            all_supported_categories = [
                "Shirts", "Tshirts", "Trousers", "Jeans", 
                "Sports Shoes", "Formal Shoes", "Casual Shoes", 
                "Watches", "Jackets", "Dresses", "Kurtas"
            ]
            
            default_cat = attrs['category']
            default_idx = all_supported_categories.index(default_cat) if default_cat in all_supported_categories else 0
            
            col_sel_label, col_sel_box = st.columns([1, 2])
            with col_sel_label:
                st.markdown("**🎯 Focus Category:**\n*(Toggle if wearing an outfit)*")
            with col_sel_box:
                focus_category = st.selectbox(
                    "Select item to recommend for:",
                    all_supported_categories,
                    index=default_idx,
                    help="Select which piece of your clothing to generate recommendations for (e.g., focus on your Shirt or your Trousers/Pants)."
                )
                
            # Task 2: Duplicate check
            dup_result = engine.check_duplicate_image(embedding, threshold=0.88)
            if dup_result.get("is_duplicate"):
                st.markdown(f"""
                <div class="dup-alert">
                    ⚠️ <b>Duplicate Detected!</b> Matches an existing catalog item 
                    (Similarity: <b>{dup_result['similarity']*100:.1f}%</b>, Cluster ID: <b>{dup_result['cluster_id']}</b>).
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="unique-alert">
                    ✅ <b>Unique Product:</b> Verified unique item (Max catalog similarity: <b>{dup_result.get('similarity', 0)*100:.1f}%</b>).
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown('</div>', unsafe_allow_html=True)

        # ---------------------------------------------------------
        # TASK 1: Visually Similar Products
        # ---------------------------------------------------------
        st.markdown(f"### 🔎 1. Visually Similar Products: *{focus_category}* (FAISS Cosine Similarity)")
        st.caption(f"Retrieved top matching items from catalog matching visual style of your **{focus_category}**.")
        
        sim_products = engine.search_by_image(embedding, k=4, category_filter=focus_category)
        if not sim_products:
            # Fallback without strict filter
            sim_products = engine.search_by_image(embedding, k=4)
            
        if sim_products:
            sim_cols = st.columns(4)
            for i, p in enumerate(sim_products[:4]):
                with sim_cols[i]:
                    img_p = p.get("image_path")
                    sim_pct = p.get("similarity_score", 0) * 100
                    p_name = p.get("productDisplayName", p.get("product_type", "Product"))
                    
                    st.markdown('<div class="product-card">', unsafe_allow_html=True)
                    display_img, is_real = get_product_display_image(img_p, p.get("product_type", focus_category))
                    if display_img is not None:
                        st.image(display_img, use_container_width=True)
                    else:
                        st.image("https://via.placeholder.com/200x250?text=Product", use_container_width=True)
                        
                    st.markdown(f'<div class="product-title" title="{p_name}">{p_name}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="product-category">{p.get("product_type", focus_category)} · {p.get("baseColour", "")}</div>', unsafe_allow_html=True)
                    
                    pill_class = "sim-high" if sim_pct >= 75 else "sim-mid"
                    st.markdown(f'<span class="similarity-pill {pill_class}">Match: {sim_pct:.1f}%</span>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("No matching products found in index.")

        # ---------------------------------------------------------
        # TASK 1: Rule-Based Complementary Product Recommendations
        # ---------------------------------------------------------
        st.markdown("---")
        st.markdown(f"### 🛍️ 2. Smart Complementary Product Recommendations for *{focus_category}*")
        
        comp_rules = get_complementary_recommendations(focus_category)
        
        st.markdown(f"""
        > 💡 **Recommendation Rule Triggered:** 
        > For product category **`{focus_category}`**, the engine recommends pairing with: **`{'`, `'.join(comp_rules)}`**.
        """)
        
        comp_items = engine.get_complementary_products(focus_category, n_per_rec=1)
        
        comp_cols = st.columns(len(comp_rules))
        for i, rec_cat in enumerate(comp_rules):
            with comp_cols[i]:
                st.markdown(f"#### ➕ {rec_cat}")
                matched_list = comp_items.get(rec_cat, [])
                if matched_list and len(matched_list) > 0:
                    matched = matched_list[0]
                    m_path = matched.get("image_path")
                    m_title = matched.get("productDisplayName", rec_cat)
                    
                    st.markdown('<div class="product-card">', unsafe_allow_html=True)
                    display_comp, is_real = get_product_display_image(m_path, rec_cat)
                    if display_comp is not None:
                        st.image(display_comp, use_container_width=True)
                    else:
                        st.image(f"https://via.placeholder.com/200x250?text={rec_cat}", use_container_width=True)
                    st.markdown(f'<div class="product-title" title="{m_title}">{m_title}</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.info(f"Recommended pairing: {rec_cat}")

# -----------------------------------------------------------------------------
# MODE 2: Reverse Product Search (Task 3)
# -----------------------------------------------------------------------------
elif selected_mode == "🔍 Reverse Product Search (Text to Product)":
    st.markdown("### 🔍 Reverse Product Search Engine (Text-to-Product)")
    st.caption("Search across the fashion catalog using natural language queries powered by CLIP Text Encoder & FAISS Vector Search.")
    
    col_q, col_btn = st.columns([4, 1])
    with col_q:
        search_query = st.text_input(
            "Enter text query:",
            value="blue casual shirt",
            placeholder="e.g. blue casual shirt, black running shoes, red evening dress, leather watch"
        )
    with col_btn:
        st.write("")
        st.write("")
        do_search = st.button("🔎 Search", use_container_width=True, type="primary")
        
    # Quick preset chips
    st.markdown("**Quick Suggestions:**")
    preset_cols = st.columns(5)
    presets = ["blue casual shirt", "black running shoes", "formal trousers", "leather watch", "white sneakers"]
    
    for i, p_query in enumerate(presets):
        if preset_cols[i].button(p_query, key=f"pre_{i}", use_container_width=True):
            search_query = p_query
            do_search = True
            
    st.divider()
    
    # Run search
    if search_query:
        with st.spinner(f"Searching catalog for: '{search_query}'..."):
            results = engine.search_by_text(search_query, k=8)
            
        if results:
            st.markdown(f"#### Results for: *\"{search_query}\"* ({len(results)} matches from {engine.faiss_index.ntotal:,} products)")
            
            # Display in grid
            res_cols = st.columns(4)
            for i, item in enumerate(results):
                with res_cols[i % 4]:
                    img_path = item.get("image_path")
                    score_pct = item.get("similarity_score", 0) * 100
                    title = item.get("productDisplayName", item.get("product_type", "Product"))
                    cat = item.get("product_type", "Fashion Item")
                    
                    st.markdown('<div class="product-card">', unsafe_allow_html=True)
                    display_res, is_real = get_product_display_image(img_path, cat)
                    if display_res is not None:
                        st.image(display_res, use_container_width=True)
                    else:
                        st.image("https://via.placeholder.com/200x250?text=Product", use_container_width=True)
                        
                    st.markdown(f'<div class="product-title" title="{title}">{title}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="product-category">{cat} · {item.get("baseColour", "")}</div>', unsafe_allow_html=True)
                    
                    pill_class = "sim-high" if score_pct >= 28 else "sim-mid"
                    st.markdown(f'<span class="similarity-pill {pill_class}">Cosine Score: {score_pct:.1f}%</span>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.write("")
        else:
            st.warning("No matches found. Ensure catalog index is loaded.")

# -----------------------------------------------------------------------------
# MODE 3: Unique Catalog & Duplicate Cleaner (Task 2)
# -----------------------------------------------------------------------------
elif selected_mode == "🗂️ Unique Catalog & Duplicate Cleaner":
    st.markdown("### 🗂️ Unique Product Catalog Creation & Deduplication (Task 2)")
    st.caption("AI-powered unsupervised duplicate detection using ViT/CLIP embeddings and DBSCAN clustering.")
    
    if engine.df_catalog is not None and "cluster_id" in engine.df_catalog.columns:
        total_p = len(engine.df_catalog)
        dup_items = len(engine.df_catalog[engine.df_catalog["cluster_id"] != -1])
        unique_p = len(engine.unique_catalog) if engine.unique_catalog is not None else total_p
        compression = ((total_p - unique_p) / total_p * 100) if total_p > 0 else 0
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Catalog Listings", f"{total_p:,}")
        m2.metric("Duplicate Listings Identified", f"{dup_items:,}")
        m3.metric("Clean Unique Products", f"{unique_p:,}")
        m4.metric("Catalog Size Reduction", f"{compression:.1f}%")
        
        st.divider()
        
        st.markdown("#### 🔍 Browse Duplicate Product Groups")
        cluster_ids = sorted([c for c in engine.df_catalog["cluster_id"].unique() if c != -1])
        
        if cluster_ids:
            selected_cluster = st.selectbox(
                "Select a duplicate cluster group to inspect:",
                cluster_ids,
                format_func=lambda c: f"Cluster #{c} ({len(engine.df_catalog[engine.df_catalog['cluster_id'] == c])} duplicates)"
            )
            
            cluster_rows = engine.df_catalog[engine.df_catalog["cluster_id"] == selected_cluster]
            st.write(f"Displaying **{len(cluster_rows)}** seller duplicate listings grouped under **Cluster #{selected_cluster}**:")
            
            cols = st.columns(min(len(cluster_rows), 4))
            for i, (_, row) in enumerate(cluster_rows.iterrows()):
                with cols[i % 4]:
                    img_p = row.get("image_path")
                    st.markdown('<div class="product-card">', unsafe_allow_html=True)
                    display_dup, is_real = get_product_display_image(img_p, row.get("product_type", ""))
                    if display_dup is not None:
                        st.image(display_dup, use_container_width=True)
                    else:
                        st.image("https://via.placeholder.com/200x250?text=Duplicate", use_container_width=True)
                    st.caption(f"ID: {row['id']} | {row.get('productDisplayName', '')}")
                    if i == 0:
                        st.success("⭐ Selected Representative")
                    else:
                        st.warning("⚠️ Redundant Duplicate")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
            st.divider()
            
            # Export clean catalog
            st.markdown("#### 📥 Export Clean Unique Catalog")
            csv_data = engine.unique_catalog.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Unique Catalog (CSV)",
                data=csv_data,
                file_name="clean_unique_fashion_catalog.csv",
                mime="text/csv",
                type="primary"
            )
        else:
            st.info("No multi-item duplicate clusters detected under the current DBSCAN threshold.")
    else:
        st.info("Run clustering or ensure catalog is indexed to view duplicate analysis.")

# -----------------------------------------------------------------------------
# MODE 4: Project Architecture & Reports
# -----------------------------------------------------------------------------
elif selected_mode == "📑 Project Architecture & Reports":
    st.markdown("### 📑 AI System Architecture & Task Specifications")
    
    t1, t2, t3 = st.tabs([
        "Task 1: AI Recommendation Engine",
        "Task 2: Catalog Deduplication",
        "Task 3: Reverse Product Search"
    ])
    
    with t1:
        st.markdown("""
        ### Task 1: AI Product Intelligence System
        **Goal:** Go beyond traditional visual search by understanding product semantics and recommending complete outfits / complementary items.
        
        **Pipeline Flow:**
        ```
        Input Image (Camera / Gallery)
             │
             ▼
        BLIP Vision-Language Model  ➔  Generates Natural Caption
             │
             ▼
        Prompt-Ensembled Classifier  ➔  Identifies Category (e.g. Shirts / Trousers)
             │
             ▼
        FAISS Vector Index  +  Rule Engine (Shirts ➔ Jeans, Trousers, Shoes, Watch)
             │
             ▼
        Visual Display: Enhanced Sharp Images + Similar Items + Complementary Outfits
        ```
        """)
        
    with t2:
        st.markdown("""
        ### Task 2: Unique Product Catalog Creation
        **Goal:** Eliminate seller duplicate listings across e-commerce marketplaces to build a clean, unified catalog.
        
        **Pipeline Flow:**
        ```
        Product Images
             │
             ▼
        Vision Transformer (ViT) / CLIP  ➔  Extract 512d/768d Embeddings
             │
             ▼
        Cosine Distance Metric  ➔  Measure inter-item visual similarity
             │
             ▼
        DBSCAN Clustering (eps=0.15, min_samples=2)  ➔  Group duplicates
             │
             ▼
        Representative Selection  ➔  Produce Clean Unique Catalog
        ```
        """)
        
    with t3:
        st.markdown("""
        ### Task 3: Reverse Product Search System
        **Goal:** Enable users to discover products through free-form natural language queries.
        
        **Pipeline Flow:**
        ```
        User Query ("blue casual shirt")
             │
             ▼
        CLIP Text Encoder  ➔  Joint Multimodal Embedding
             │
             ▼
        FAISS IndexFlatIP  ➔  Fast Cosine Inner Product Search
             │
             ▼
        Ranked Results with Similarity Scores & Product Details
        ```
        """)
