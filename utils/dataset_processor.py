# utils/dataset_processor.py - UPDATED FOR YOUR STRUCTURE
import json
import os
import cv2
import numpy as np
from pathlib import Path
import shutil
import random

class DatasetProcessor:
    """Process HouseExpo and RPLAN datasets for training"""
    
    def __init__(self):
        # YOUR EXACT PATHS
        self.houseexpo_path = Path("data/datasets/HouseExpo-master")
        self.rplan_path = Path("data/datasets/FloorplanTransformation-master")
        
        # Check if datasets exist
        print(f"HouseExpo path exists: {self.houseexpo_path.exists()}")
        print(f"RPLAN path exists: {self.rplan_path.exists()}")
        
        # Create output directories
        self.output_dir = Path("data/processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.train_dir = self.output_dir / "train"
        self.val_dir = self.output_dir / "val" 
        self.test_dir = self.output_dir / "test"
        
        for dir_path in [self.train_dir, self.val_dir, self.test_dir]:
            dir_path.mkdir(exist_ok=True)
    
    def explore_houseexpo(self):
        """Check HouseExpo dataset structure"""
        print("\n=== Exploring HouseExpo ===")
        
        if not self.houseexpo_path.exists():
            print("HouseExpo not found!")
            return
        
        # List all files/folders
        for item in self.houseexpo_path.iterdir():
            print(f"  {item.name}")
            
            if item.is_dir():
                # Show some files in subdirectories
                subfiles = list(item.glob("*"))[:3]
                for sub in subfiles:
                    print(f"    - {sub.name}")
        
        # Try to find images
        image_files = list(self.houseexpo_path.rglob("*.png")) + list(self.houseexpo_path.rglob("*.jpg"))
        print(f"\nFound {len(image_files)} image files")
        
        if image_files:
            print("Sample images:")
            for img in image_files[:5]:
                print(f"  - {img.relative_to(self.houseexpo_path)}")
    
    def explore_rplan(self):
        """Check RPLAN dataset structure"""
        print("\n=== Exploring RPLAN ===")
        
        if not self.rplan_path.exists():
            print("RPLAN not found!")
            return
        
        # List all files/folders
        for item in self.rplan_path.iterdir():
            print(f"  {item.name}")
            
            if item.is_dir():
                subfiles = list(item.glob("*"))[:3]
                for sub in subfiles:
                    print(f"    - {sub.name}")
        
        # Try to find images
        image_files = list(self.rplan_path.rglob("*.png")) + list(self.rplan_path.rglob("*.jpg"))
        print(f"\nFound {len(image_files)} image files")
        
        return image_files
    
    def process_simple(self, max_samples=100):
        """Simple dataset processing for hackathon"""
        print("\n=== Processing Datasets (Simple) ===")
        
        processed_count = 0
        
        # Process HouseExpo if exists
        if self.houseexpo_path.exists():
            print("Processing HouseExpo...")
            processed_count += self._process_simple_houseexpo(max_samples//2)
        
        # Process RPLAN if exists  
        if self.rplan_path.exists():
            print("Processing RPLAN...")
            processed_count += self._process_simple_rplan(max_samples//2)
        
        # Split into train/val/test
        if processed_count > 0:
            self._simple_split(processed_count)
        
        print(f"\n✅ Processed {processed_count} total samples")
        return processed_count
    
    def _process_simple_houseexpo(self, max_samples):
        """Simple HouseExpo processing"""
        processed = 0
        
        # Try to find images in common locations
        possible_locations = [
            self.houseexpo_path / "png",
            self.houseexpo_path / "images",
            self.houseexpo_path / "data",
            self.houseexpo_path
        ]
        
        image_files = []
        for location in possible_locations:
            if location.exists():
                found = list(location.glob("*.png")) + list(location.glob("*.jpg"))
                image_files.extend(found)
                if found:
                    print(f"  Found images in: {location.relative_to(self.houseexpo_path)}")
                    break
        
        # Limit samples
        image_files = image_files[:max_samples]
        
        for i, img_path in enumerate(image_files):
            try:
                # Load image
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                # Simple room detection using contours
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                rooms = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area > 500:  # Minimum room size
                        x, y, w, h = cv2.boundingRect(cnt)
                        rooms.append({
                            'bbox': [x, y, w, h],
                            'area': area,
                            'type': random.randint(0, 7)  # Random type for now
                        })
                
                # Save as numpy file
                save_path = self.train_dir / f"houseexpo_{i:04d}.npz"
                np.savez_compressed(
                    save_path,
                    image=img,
                    rooms=rooms,
                    image_path=str(img_path)
                )
                
                processed += 1
                
                if processed % 10 == 0:
                    print(f"  Processed {processed} images...")
                    
            except Exception as e:
                print(f"  Error processing {img_path.name}: {e}")
                continue
        
        return processed
    
    def _process_simple_rplan(self, max_samples):
        """Simple RPLAN processing"""
        processed = 0
        
        # Find RPLAN images
        image_files = list(self.rplan_path.rglob("*.png")) + list(self.rplan_path.rglob("*.jpg"))
        image_files = image_files[:max_samples]
        
        for i, img_path in enumerate(image_files):
            try:
                # Load image
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                # RPLAN images are usually binary (black/white)
                # Simple processing
                if len(img.shape) == 3:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                else:
                    gray = img
                
                _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                rooms = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area > 300:
                        x, y, w, h = cv2.boundingRect(cnt)
                        rooms.append({
                            'bbox': [x, y, w, h],
                            'area': area,
                            'type': random.randint(0, 7)
                        })
                
                # Save
                save_path = self.train_dir / f"rplan_{i:04d}.npz"
                np.savez_compressed(
                    save_path,
                    image=img,
                    rooms=rooms,
                    image_path=str(img_path)
                )
                
                processed += 1
                
                if processed % 10 == 0:
                    print(f"  Processed {processed} images...")
                    
            except Exception as e:
                print(f"  Error processing {img_path.name}: {e}")
                continue
        
        return processed
    
    def _simple_split(self, total_samples):
        """Simple train/val/test split"""
        print("\nSplitting dataset...")
        
        # Get all processed files
        all_files = list(self.train_dir.glob("*.npz"))
        random.shuffle(all_files)
        
        # Split: 70% train, 15% val, 15% test
        n_train = int(len(all_files) * 0.7)
        n_val = int(len(all_files) * 0.15)
        
        train_files = all_files[:n_train]
        val_files = all_files[n_train:n_train + n_val]
        test_files = all_files[n_train + n_val:]
        
        # Move to appropriate directories
        for f in val_files:
            shutil.move(str(f), str(self.val_dir / f.name))
        
        for f in test_files:
            shutil.move(str(f), str(self.test_dir / f.name))
        
        print(f"  Train: {len(train_files)} samples")
        print(f"  Val: {len(val_files)} samples")
        print(f"  Test: {len(test_files)} samples")
        
        # Create dataset info
        info = {
            'total_samples': len(all_files),
            'train_samples': len(train_files),
            'val_samples': len(val_files),
            'test_samples': len(test_files),
            'datasets': ['HouseExpo', 'RPLAN'],
            'split_ratio': [0.7, 0.15, 0.15]
        }
        
        with open(self.output_dir / "dataset_info.json", 'w') as f:
            json.dump(info, f, indent=2)
        
        return info

def main():
    """Main function to run dataset processing"""
    processor = DatasetProcessor()
    
    # First explore what we have
    processor.explore_houseexpo()
    processor.explore_rplan()
    
    # Process datasets
    print("\n" + "="*50)
    print("STARTING DATASET PROCESSING")
    print("="*50)
    
    total = processor.process_simple(max_samples=200)  # Process 200 samples
    
    if total > 0:
        print(f"\n🎉 Successfully processed {total} samples!")
        print(f"Data saved to: {processor.output_dir}")
        print("\nNext steps:")
        print("1. Run: python train_model.py  (to train AI model)")
        print("2. Run: python app.py          (to start web app)")
    else:
        print("\n❌ No data processed. Check dataset paths.")

if __name__ == "__main__":
    main()