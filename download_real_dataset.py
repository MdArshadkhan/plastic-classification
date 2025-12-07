import os
import zipfile
import requests
from tqdm import tqdm
import shutil
import random
from PIL import Image
import numpy as np

def download_dataset():
    """Download real plastic/waste datasets"""
    
    print("📦 Downloading real datasets...")
    
    # Create directories
    os.makedirs("downloads", exist_ok=True)
    os.makedirs("real_dataset", exist_ok=True)
    
    # We'll use multiple sources for better coverage
    dataset_sources = [
        {
            "name": "trashnet",
            "url": "https://github.com/garythung/trashnet/archive/master.zip",
            "type": "waste_general"
        },
        {
            "name": "plastic_waste_images",
            "url": "https://github.com/priya-dwivedi/plastic-waste-detector/archive/main.zip",
            "type": "plastic_specific"
        }
    ]
    
    for source in dataset_sources:
        try:
            print(f"\n🔗 Downloading {source['name']}...")
            filename = source['url'].split('/')[-1]
            filepath = f"downloads/{filename}"
            
            # Download
            response = requests.get(source['url'], stream=True)
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f, tqdm(
                desc=filename,
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for data in response.iter_content(chunk_size=1024):
                    size = f.write(data)
                    pbar.update(size)
            
            # Extract
            print(f"📂 Extracting {filename}...")
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall("real_dataset")
            
            print(f"✅ {source['name']} downloaded and extracted")
            
        except Exception as e:
            print(f"⚠️  Failed to download {source['name']}: {e}")
            continue

def organize_trashnet_dataset():
    """Organize Trashnet dataset into our structure"""
    
    print("\n🗂️  Organizing Trashnet dataset...")
    
    trashnet_path = "real_dataset/trashnet-master/data"
    
    if not os.path.exists(trashnet_path):
        print("❌ Trashnet dataset not found!")
        return 0
    
    # Map Trashnet classes to our categories
    # Trashnet has: cardboard, glass, metal, paper, plastic, trash
    # We'll map them to our 5 categories intelligently
    category_mapping = {
        'plastic': 'PET',  # Most plastic bottles in trashnet are PET
        'trash': 'OTHERS',
        'cardboard': 'OTHERS',
        'glass': 'OTHERS', 
        'metal': 'OTHERS',
        'paper': 'OTHERS'
    }
    
    total_images = 0
    
    # Process each class folder in Trashnet
    for trashnet_class in os.listdir(trashnet_path):
        class_path = os.path.join(trashnet_path, trashnet_class)
        
        if not os.path.isdir(class_path):
            continue
        
        # Determine our category
        our_category = category_mapping.get(trashnet_class, 'OTHERS')
        
        print(f"  Processing {trashnet_class} → {our_category}")
        
        # Get all images
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if not images:
            continue
        
        # Shuffle and split (80% train, 20% test)
        random.shuffle(images)
        split_idx = int(0.8 * len(images))
        train_images = images[:split_idx]
        test_images = images[split_idx:]
        
        # Create directories
        train_dir = f"dataset/train/{our_category}"
        test_dir = f"dataset/test/{our_category}"
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Copy training images
        for img in train_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(train_dir, f"trashnet_{trashnet_class}_{img}")
            shutil.copy2(src, dst)
            total_images += 1
        
        # Copy test images
        for img in test_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(test_dir, f"trashnet_{trashnet_class}_{img}")
            shutil.copy2(src, dst)
            total_images += 1
        
        print(f"    Copied {len(train_images)} train, {len(test_images)} test images")
    
    return total_images

def organize_plastic_detector_dataset():
    """Organize plastic waste detector dataset"""
    
    print("\n🗂️  Organizing Plastic Waste Detector dataset...")
    
    plastic_path = "real_dataset/plastic-waste-detector-main"
    
    if not os.path.exists(plastic_path):
        print("❌ Plastic waste detector dataset not found!")
        return 0
    
    # This dataset might have specific plastic types
    # We'll search for images and categorize based on filename/keywords
    
    total_images = 0
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG')
    
    # Keywords to identify plastic types
    plastic_keywords = {
        'PET': ['bottle', 'pet', 'water', 'soda', 'transparent'],
        'HDPE': ['jug', 'hdp', 'milk', 'detergent', 'opaque'],
        'PVC': ['pipe', 'pvc', 'vinyl', 'credit', 'blister'],
        'PP': ['container', 'pp', 'yogurt', 'lid', 'cap'],
        'OTHERS': []  # Catch-all
    }
    
    # Walk through all files
    for root, dirs, files in os.walk(plastic_path):
        for file in files:
            if file.lower().endswith(image_extensions):
                file_lower = file.lower()
                
                # Determine category based on filename or path
                category = 'OTHERS'  # Default
                
                for plastic_type, keywords in plastic_keywords.items():
                    for keyword in keywords:
                        if keyword in file_lower or keyword in root.lower():
                            category = plastic_type
                            break
                    if category != 'OTHERS':
                        break
                
                # Train/test split
                is_train = random.random() < 0.8
                target_dir = "dataset/train" if is_train else "dataset/test"
                
                # Create directory
                category_dir = os.path.join(target_dir, category)
                os.makedirs(category_dir, exist_ok=True)
                
                # Copy file
                src = os.path.join(root, file)
                dst = os.path.join(category_dir, f"plastic_{category}_{file}")
                
                try:
                    shutil.copy2(src, dst)
                    total_images += 1
                except Exception as e:
                    print(f"⚠️  Error copying {file}: {e}")
    
    return total_images

def create_synthetic_plastic_images():
    """Create realistic synthetic plastic images for missing categories"""
    
    print("\n🎨 Creating realistic synthetic plastic images...")
    
    categories = ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']
    
    # Realistic colors for different plastics
    plastic_colors = {
        'PET': [
            (255, 220, 220, 180),  # Clear/reddish
            (220, 240, 255, 160),  # Blue tint
            (255, 255, 220, 200)   # Clear/yellowish
        ],
        'HDPE': [
            (240, 240, 240, 255),  # Opaque white
            (255, 245, 220, 240),  # Milky
            (220, 230, 240, 230)   # Blue-gray
        ],
        'PVC': [
            (180, 180, 180, 220),  # Gray
            (255, 220, 220, 200),  # Pinkish
            (220, 255, 220, 210)   # Greenish
        ],
        'PP': [
            (255, 255, 180, 230),  # Yellow
            (255, 220, 255, 220),  # Purple
            (180, 255, 255, 230)   # Cyan
        ],
        'OTHERS': [
            (200, 180, 150, 220),  # Brown
            (150, 150, 150, 240),  # Dark gray
            (255, 180, 120, 210)   # Orange
        ]
    }
    
    # Plastic bottle shapes and patterns
    plastic_patterns = {
        'PET': ['bottle', 'transparent', 'sparkling'],
        'HDPE': ['jug', 'opaque', 'thick'],
        'PVC': ['pipe', 'rigid', 'sheet'],
        'PP': ['container', 'lid', 'flexible'],
        'OTHERS': ['mixed', 'composite', 'unknown']
    }
    
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    
    total_created = 0
    
    for category in categories:
        print(f"  Creating {category} images...")
        
        # Check how many images we already have
        train_dir = f"dataset/train/{category}"
        test_dir = f"dataset/test/{category}"
        
        existing_train = len([f for f in os.listdir(train_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists(train_dir) else 0
        existing_test = len([f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists(test_dir) else 0
        
        # Create directories if they don't exist
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Create synthetic images only if we have few real images
        if existing_train < 50:  # If less than 50 training images
            for i in range(50 - existing_train):
                # Random plastic color
                colors = plastic_colors[category]
                base_color = colors[np.random.randint(0, len(colors))]
                
                # Create base image
                img = Image.new('RGBA', (224, 224), base_color)
                
                # Add realistic texture
                texture = np.random.randint(-30, 30, (224, 224, 4), dtype=np.int16)
                img_array = np.array(img, dtype=np.int16) + texture
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_array, 'RGBA').convert('RGB')
                
                # Add plastic features
                draw = ImageDraw.Draw(img)
                
                # Add recycling triangle
                draw.polygon([(50, 50), (100, 50), (75, 100)], outline='black', width=2)
                
                # Add recycling number
                recycle_numbers = {'PET': '1', 'HDPE': '2', 'PVC': '3', 'PP': '5', 'OTHERS': '7'}
                draw.text((70, 65), recycle_numbers[category], fill='black')
                
                # Add plastic type text
                pattern = plastic_patterns[category][i % len(plastic_patterns[category])]
                draw.text((20, 150), f"{category}\n{pattern}", fill='black')
                
                # Save
                img.save(f"{train_dir}/synth_{category}_{i:03d}.jpg")
                total_created += 1
        
        if existing_test < 10:  # If less than 10 test images
            for i in range(10 - existing_test):
                colors = plastic_colors[category]
                base_color = colors[np.random.randint(0, len(colors))]
                
                img = Image.new('RGBA', (224, 224), base_color)
                texture = np.random.randint(-30, 30, (224, 224, 4), dtype=np.int16)
                img_array = np.array(img, dtype=np.int16) + texture
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_array, 'RGBA').convert('RGB')
                
                draw = ImageDraw.Draw(img)
                draw.polygon([(60, 60), (90, 60), (75, 90)], outline='black', width=2)
                
                recycle_numbers = {'PET': '1', 'HDPE': '2', 'PVC': '3', 'PP': '5', 'OTHERS': '7'}
                draw.text((72, 70), recycle_numbers[category], fill='black')
                
                pattern = plastic_patterns[category][i % len(plastic_patterns[category])]
                draw.text((30, 160), f"TEST {category}\n{pattern}", fill='black')
                
                img.save(f"{test_dir}/synth_test_{category}_{i:03d}.jpg")
                total_created += 1
    
    print(f"✅ Created {total_created} synthetic images")
    return total_created

def check_dataset_balance():
    """Check and display dataset statistics"""
    
    print("\n📊 Dataset Statistics:")
    print("=" * 50)
    
    total_train = 0
    total_test = 0
    
    for split in ['train', 'test']:
        print(f"\n{split.upper()} SET:")
        for category in ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']:
            category_dir = f"dataset/{split}/{category}"
            if os.path.exists(category_dir):
                files = [f for f in os.listdir(category_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
                count = len(files)
                
                if split == 'train':
                    total_train += count
                else:
                    total_test += count
                
                print(f"  {category}: {count} images")
                
                # List first few files
                if files and len(files) <= 5:
                    print(f"    Files: {', '.join(files[:3])}{'...' if len(files) > 3 else ''}")
            else:
                print(f"  {category}: 0 images (directory not found)")
    
    print("\n" + "=" * 50)
    print(f"📈 Total Training Images: {total_train}")
    print(f"📈 Total Test Images: {total_test}")
    print(f"📈 Grand Total: {total_train + total_test}")
    
    # Check minimum requirements
    min_per_class = 20
    for split in ['train', 'test']:
        for category in ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']:
            category_dir = f"dataset/{split}/{category}"
            if os.path.exists(category_dir):
                files = [f for f in os.listdir(category_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
                if len(files) < min_per_class and split == 'train':
                    print(f"⚠️  Warning: {split}/{category} has only {len(files)} images (minimum {min_per_class} recommended)")
    
    return total_train + total_test

def create_sample_images_for_categories():
    """Create quick sample images for any empty categories"""
    
    print("\n🖼️  Creating minimum sample images for any empty categories...")
    
    from PIL import Image, ImageDraw
    
    categories = ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']
    category_colors = {
        'PET': (255, 200, 200),
        'HDPE': (200, 255, 200),
        'PVC': (200, 200, 255),
        'PP': (255, 255, 200),
        'OTHERS': (200, 200, 200)
    }
    
    created = 0
    
    for category in categories:
        for split in ['train', 'test']:
            dir_path = f"dataset/{split}/{category}"
            os.makedirs(dir_path, exist_ok=True)
            
            # Count existing images
            existing = len([f for f in os.listdir(dir_path) if f.endswith(('.jpg', '.jpeg', '.png'))])
            
            # Create minimum of 5 images per category per split
            needed = max(0, 5 - existing)
            
            for i in range(needed):
                img = Image.new('RGB', (224, 224), category_colors[category])
                draw = ImageDraw.Draw(img)
                
                # Add text
                draw.text((70, 100), f"{category}", fill=(0, 0, 0))
                draw.text((50, 130), f"Sample {i+1}", fill=(0, 0, 0))
                
                # Add recycling symbol
                draw.ellipse([80, 50, 140, 110], outline='black', width=2)
                draw.text((100, 75), "♻", fill='black')
                
                # Save
                filename = f"sample_{split}_{category}_{i:02d}.jpg"
                img.save(os.path.join(dir_path, filename))
                created += 1
    
    if created > 0:
        print(f"✅ Created {created} sample images")
    
    return created

def main():
    """Main function to organize the dataset"""
    
    print("🚀 PLASTIC DATASET ORGANIZATION")
    print("=" * 60)
    
    # Step 1: Create directory structure
    print("\n1️⃣  Creating directory structure...")
    for split in ['train', 'test']:
        for category in ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']:
            os.makedirs(f"dataset/{split}/{category}", exist_ok=True)
    print("✅ Directory structure created")
    
    # Step 2: Download datasets
    print("\n2️⃣  Downloading real datasets...")
    download_dataset()
    
    # Step 3: Organize Trashnet
    print("\n3️⃣  Organizing Trashnet dataset...")
    trashnet_images = organize_trashnet_dataset()
    print(f"   Organized {trashnet_images} images from Trashnet")
    
    # Step 4: Organize Plastic Waste Detector
    print("\n4️⃣  Organizing Plastic Waste Detector dataset...")
    plastic_images = organize_plastic_detector_dataset()
    print(f"   Organized {plastic_images} images from Plastic Waste Detector")
    
    # Step 5: Create synthetic images for missing data
    print("\n5️⃣  Creating synthetic images...")
    synthetic_images = create_synthetic_plastic_images()
    
    # Step 6: Create minimum samples for any empty categories
    print("\n6️⃣  Ensuring minimum samples in all categories...")
    sample_images = create_sample_images_for_categories()
    
    # Step 7: Check dataset balance
    print("\n7️⃣  Analyzing dataset...")
    total_images = check_dataset_balance()
    
    # Final summary
    print("\n" + "=" * 60)
    print("🎉 DATASET ORGANIZATION COMPLETE!")
    print("=" * 60)
    
    print(f"\n📊 Final Summary:")
    print(f"   Real images from datasets: {trashnet_images + plastic_images}")
    print(f"   Synthetic images created: {synthetic_images}")
    print(f"   Sample images created: {sample_images}")
    print(f"   Total images: {total_images}")
    
    print(f"\n📁 Dataset location:")
    print(f"   Training: dataset/train/")
    print(f"   Testing:  dataset/test/")
    
    print(f"\n🎯 Next steps:")
    print(f"   1. Run the training notebook: 03_model_training_compatible.ipynb")
    print(f"   2. Check dataset visualization in the notebook")
    print(f"   3. Train your model!")
    
    # Quick verification
    print(f"\n🔍 Quick verification:")
    for category in ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']:
        train_count = len([f for f in os.listdir(f"dataset/train/{category}") 
                          if f.endswith(('.jpg', '.jpeg', '.png'))])
        test_count = len([f for f in os.listdir(f"dataset/test/{category}") 
                         if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"   {category}: {train_count} train, {test_count} test images")

if __name__ == "__main__":
    main()