# 👗 AI Fashion Intelligence & Reverse Visual Search Suite

An end-to-end Multimodal Computer Vision & Generative AI application for E-Commerce fashion intelligence, built as per the instructions in the project reports (**Task 1**, **Task 2**, and **Task 3**) and provided notebooks (**Day-1**, **Day-2**, and **Day-3**).

---

## 🌟 Key Features

### 1. 📸 Live Product Analyzer (Camera & Gallery Input)
- **Live Camera Capture**: Real-time snapshot taking via your webcam.
- **Gallery Upload**: Upload any custom image (`.jpg`, `.jpeg`, `.png`, `.webp`).
- **Instant Sample Gallery**: One-click quick selection from curated fashion items (Blue Casual Shirt, White T-Shirt, Denim Jeans, Sports Shoes, Red Dress, Luxury Watch, Leather Jacket, Handbag).

### 2. 🧠 Task 1: Smart Product Recommendation Engine
- **Vision-Language Understanding (BLIP)**: Powered by `Salesforce/blip-image-captioning-base` to automatically produce rich natural language descriptions of product visuals.
- **Automated Category & Attribute Extraction**: Identifies product type, master category, dominant color, and target gender.
- **FAISS Visual Similarity Search**: Uses normalized 512-d CLIP vector embeddings and an inner-product index (`IndexFlatIP`) for sub-millisecond retrieval of visually matching items.
- **Knowledge-Base Rule Engine**: Recommends complementary items based on fashion styling logic (e.g., `Shirts ➔ Jeans, Shoes, Watch` | `Sports Shoes ➔ Sports Socks, Fitness Watch, Water Bottle` | `Dresses ➔ Handbag, Heels, Jewellery`).
- **Visual Complementary Grid**: Displays real, matching complementary product images retrieved directly from the catalog.

### 3. 🗂️ Task 2: Unique Product Catalog Creation & Duplicate Detection
- **Duplicate & Near-Duplicate Identification**: Compares query embeddings against indexed catalog items using cosine similarity.
- **DBSCAN Clustering**: Implements unsupervised clustering (`eps=0.15, min_samples=2, metric="cosine"`) to group duplicate product listings uploaded by different sellers.
- **Clean Unique Catalog Generator**: Automatically picks cluster representatives and filters noise to export a deduplicated catalog.
- **Catalog Health Metrics**: Live statistics on total listings, duplicate counts, unique catalog size, and size reduction percentage.
- **CSV Catalog Export**: One-click download of the clean, deduplicated product catalog.

### 4. 🔍 Task 3: Reverse Product Search (Text to Product)
- **Multimodal Text-to-Image Search**: Enter natural language text queries (e.g., `"blue casual shirt"`, `"black running shoes"`, `"red dress"`, `"luxury watch"`).
- **CLIP Text Encoder**: Converts textual search intent into vector space (`openai/clip-vit-base-patch32`).
- **Ranked Visual Results**: Displays retrieved products with cosine match percentages, metadata tags, and color attributes.

---

## 🏗️ Architecture & AI Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT MODALITIES                         │
│   [ Live Webcam Camera ]   /   [ Gallery File Upload ]      │
└──────────────────────────────┬──────────────────────────────┘
                               │
                ┌──────────────┴──────────────┐
                ▼                             ▼
   ┌───────────────────────────┐ ┌───────────────────────────┐
   │     BLIP Model (Vision)   │ │    CLIP Vision Encoder    │
   │  Salesforce/blip-caption  │ │    ViT-B/32 (512-dim)     │
   └────────────┬──────────────┘ └────────────┬──────────────┘
                │                             │
                ▼                             ▼
   ┌───────────────────────────┐ ┌───────────────────────────┐
   │ Product Understanding     │ │ FAISS Vector Search       │
   │ • Caption Generation      │ │ • Visual Similarity Match │
   │ • Category Identification │ │ • DBSCAN Duplicate Check  │
   │ • Color & Style Detection │ │ • Sub-millisecond Lookup  │
   └────────────┬──────────────┘ └────────────┬──────────────┘
                │                             │
                ▼                             ▼
   ┌─────────────────────────────────────────────────────────┐
   │             RECOMMENDATION & RETRIEVAL ENGINE           │
   │  • Rule Engine: Category Pairing (e.g., Shirts ➔ Jeans)  │
   │  • Reverse Search: Query text ➔ CLIP Text ➔ FAISS       │
   │  • Unique Catalog: Cluster Representative Selection      │
   └─────────────────────────────────────────────────────────┘
```

---

## 📂 Project Directory Structure

```
d:\CV OEP\
├── app.py                   # Main interactive Streamlit application
├── engine.py                # Core AI Engine (BLIP, CLIP, FAISS, DBSCAN)
├── precompute_index.py      # Batch indexing & cache generation script
├── samples/                 # Curated fashion product images for quick testing
├── data/
│   ├── data_labels.csv      # Product labels and metadata
│   └── styles.csv           # Detailed product attributes
├── cache/
│   ├── catalog_embeddings.npy  # Precomputed 512-d CLIP vectors
│   ├── catalog.faiss        # Serialized FAISS IndexFlatIP
│   └── catalog_metadata.parquet # Fast cached catalog metadata
└── Task Reports:
    ├── Task1_AI_Product_Intelligence_System_Report.pdf
    ├── Task2_Unique_Product_Catalog_Creation_Report.pdf
    └── Task3_Reverse_Product_Search_Report (1).pdf
```

---

## 🚀 Running the Application

1. Clone and open a terminal in the project directory:
   ```bash
   git clone https://github.com/omdesai8898/CV-Oep.git
   cd CV-Oep
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the application:
   ```bash
   streamlit run app.py
   ```
4. Open your web browser at:
   ```
   http://localhost:8501
   ```
*(The precomputed FAISS vector index of 18,048 fashion products is included in `cache/` and loads instantly. Curated sample images will display automatically.)*

### 📸 Optional: Download Full 44,441 Image Dataset (~600 MB)
To view exact individual photos for all 18,048 items instead of curated category samples, run:
```bash
python download_images.py
```
*(Or click the **"📥 Download Full Images"** button directly inside the Streamlit app sidebar).*

---

## 📊 Datasets Used
- **Metadata & Labels**: [Data Labels Fashion Product Images Small](https://www.kaggle.com/datasets/sahandakramipour/data-labels-fashion-product-images-small)
- **Product Images**: [Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (44,441 images)
