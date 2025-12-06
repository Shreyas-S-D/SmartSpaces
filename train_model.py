# train_model.py (FIXED VERSION)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
import cv2
from torchvision import transforms

print("=" * 50)
print("SMARTSPACES AI - MODEL TRAINING")
print("=" * 50)

class SimpleFloorPlanDataset(Dataset):
    def __init__(self, data_dir, img_size=(256, 256)):
        self.data_dir = Path(data_dir)
        self.files = list(self.data_dir.glob("*.npz"))
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        print(f"Found {len(self.files)} files in {data_dir}")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx], allow_pickle=True)
        image = data['image']
        
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        image_tensor = self.transform(image)
        
        # Dummy label (room count)
        room_count = len(data['rooms']) if 'rooms' in data else 0
        label = min(room_count, 10)  # Cap at 10
        
        return image_tensor, torch.tensor(label, dtype=torch.long)

def main():
    print("\n1. Loading datasets...")
    
    # Check if we have processed data
    if not Path("data/processed/train").exists():
        print("❌ No training data found!")
        print("Run: python utils/dataset_processor.py first")
        return
    
    # Create datasets with fixed image size
    IMG_SIZE = (256, 256)
    train_dataset = SimpleFloorPlanDataset("data/processed/train", img_size=IMG_SIZE)
    val_dataset = SimpleFloorPlanDataset("data/processed/val", img_size=IMG_SIZE)
    
    if len(train_dataset) == 0:
        print("❌ No training samples available!")
        return
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Simple CNN model for room counting
    class RoomCounter(nn.Module):
        def __init__(self):
            super(RoomCounter, self).__init__()
            # Input: 3x256x256
            self.conv_layers = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 32x128x128
                
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 64x64x64
                
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 128x32x32
                
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 256x16x16
                
                nn.Conv2d(256, 512, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 512x8x8
            )
            
            self.fc_layers = nn.Sequential(
                nn.Flatten(),
                nn.Linear(512 * 8 * 8, 1024),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(1024, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, 11)  # 0-10 rooms
            )
        
        def forward(self, x):
            x = self.conv_layers(x)
            x = self.fc_layers(x)
            return x
    
    # Initialize
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model = RoomCounter().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    print("\n2. Training model...")
    print(f"Model architecture: {model}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    num_epochs = 10
    best_val_acc = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 5 == 0:
                print(f"  Batch {batch_idx}/{len(train_loader)}: Loss: {loss.item():.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        # Calculate metrics
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss/len(val_loader):.4f}, Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "data/models/best_room_counter.pth")
            print(f"  💾 Saved best model (Val Acc: {val_acc:.2f}%)")
    
    print(f"\n✅ Best validation accuracy: {best_val_acc:.2f}%")
    
    # Test on test set
    print("\n3. Testing on test set...")
    
    if Path("data/processed/test").exists():
        test_dataset = SimpleFloorPlanDataset("data/processed/test", img_size=IMG_SIZE)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        
        model.load_state_dict(torch.load("data/models/best_room_counter.pth", map_location=device))
        model.eval()
        
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_acc = 100 * test_correct / test_total
        print(f"Test Accuracy: {test_acc:.2f}%")
    else:
        print("Test set not found, skipping test...")
    
    # Save final model and info
    print("\n4. Saving model and metadata...")
    
    model_path = Path("data/models")
    model_path.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_val_acc': best_val_acc,
        'input_size': IMG_SIZE,
        'num_classes': 11
    }, model_path / "room_counter_final.pth")
    
    # Save model info
    model_info = {
        'model_name': 'SmartSpaces_RoomCounter',
        'input_size': list(IMG_SIZE),
        'num_classes': 11,
        'output_labels': '0-10 rooms',
        'training_samples': len(train_dataset),
        'validation_samples': len(val_dataset),
        'best_validation_accuracy': f"{best_val_acc:.2f}%",
        'test_accuracy': f"{test_acc:.2f}%" if 'test_acc' in locals() else "Not tested",
        'model_architecture': str(model).split('\n')[0]
    }
    
    with open(model_path / "model_info.json", 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print(f"✅ Model saved to: {model_path}/")
    print(f"✅ Model info saved to: {model_path}/model_info.json")
    
    # Print sample predictions
    print("\n5. Sample predictions:")
    model.eval()
    sample_dataset = SimpleFloorPlanDataset("data/processed/train", img_size=IMG_SIZE)
    
    with torch.no_grad():
        for i in range(min(3, len(sample_dataset))):
            image, true_label = sample_dataset[i]
            image = image.unsqueeze(0).to(device)
            
            output = model(image)
            _, predicted = torch.max(output, 1)
            
            print(f"  Sample {i+1}: Predicted {predicted.item()} rooms, Actual {true_label.item()} rooms")
    
    print("\n" + "=" * 50)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Run: python app.py")
    print("2. Open: http://localhost:8000")
    print("3. Upload floor plan images to test the model!")

if __name__ == "__main__":
    main()