"""
Download Fashion Product Images Dataset via KaggleHub
This downloads the 44,441 product image dataset (~600 MB) and links it to the app.
"""

import os
import sys

def main():
    print("=" * 60)
    print("👗 Fashion AI - Downloading Product Images Dataset")
    print("=" * 60)
    
    try:
        import kagglehub
    except ImportError:
        print("Error: kagglehub is not installed. Please run: pip install kagglehub")
        sys.exit(1)
        
    print("Downloading paramaggarwal/fashion-product-images-small...")
    print("This is a ~600 MB one-time download directly from Kaggle.")
    
    try:
        dataset_path = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
        print(f"\n✅ Dataset downloaded successfully to: {dataset_path}")
        
        # Verify images folder
        images_dir = None
        for dirpath, dirnames, filenames in os.walk(dataset_path):
            if os.path.basename(dirpath).lower() == "images" and any(f.endswith(".jpg") for f in filenames[:10]):
                images_dir = dirpath
                break
                
        if images_dir:
            print(f"✅ Found images folder: {images_dir}")
            print(f"Contains {len(os.listdir(images_dir))} product images.")
            print("\nYou can now restart Streamlit: streamlit run app.py")
        else:
            print(f"⚠️ Could not locate 'images' subfolder in {dataset_path}")
            
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("Please check your internet connection or verify access.")

if __name__ == "__main__":
    main()
