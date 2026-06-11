import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from PIL import Image

# Fix random seed for reproducible results
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(3407)

# Define data preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Resize image to 128×128
    transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
    transforms.ToTensor(),         # Convert image to tensor
    transforms.Normalize(mean=[0.5], std=[0.5])  # Normalization for single channel
])

# Load image paths and corresponding labels
root_dir = r'image'
labels = np.load(r'label.npy')  # Load labels from label.npy


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, labels, transform=None, n=None):
        self.root_dir = root_dir
        self.labels = labels
        self.transform = transform
        # Get all valid image file paths
        self.image_paths = sorted([os.path.join(root_dir, img) for img in os.listdir(root_dir) if img.endswith(('.png', '.jpg', '.jpeg'))])
        if n is not None:
            self.image_paths = self.image_paths[:n]  # Only take the first N images
            self.labels = self.labels[:n]  # Extract corresponding labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')  # Convert loaded image to grayscale
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

n = 8000  # Total number of images to use

# Create custom dataset instance
dataset = CustomDataset(root_dir=root_dir, labels=labels, transform=transform, n=n)

# Split dataset into training, validation and test sets
train_size = int(len(dataset) * 0.8)
val_size = int((len(dataset) - train_size) * 0.5)
test_size = len(dataset) - train_size - val_size
print(train_size, val_size, test_size)
train_dataset, val_test_dataset = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
val_dataset, test_dataset = torch.utils.data.random_split(val_test_dataset, [val_size, test_size])

# Create data loaders for batch sampling
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Build convolutional neural network model
class ConvNet(nn.Module):
    def __init__(self, num_classes=256):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # Input channel: 1 (grayscale)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(128 * 16 * 16, 512)  # Flattened feature size after convolution and pooling
        self.fc2 = nn.Linear(512, num_classes)  # Output layer for 256 categories
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 16 * 16)  # Flatten feature map to 1D vector
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Initialize the network model
model = ConvNet(num_classes=256)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Assign model to GPU if available, otherwise use CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Lists to record accuracy curves
train_accuracies = []
val_accuracies = []
test_accuracies = []

# Start model training
num_epochs = 100
train_loss = []
val_loss = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Calculate training set accuracy
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
    train_loss.append(running_loss / len(train_loader))
    train_accuracy = 100 * correct_train / total_train
    train_accuracies.append(train_accuracy)

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Train Accuracy: {train_accuracy:.2f}%')

    # Model validation phase
    model.eval()
    correct_val = 0
    total_val = 0
    running_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
    val_loss.append(running_loss / len(val_loader))
    val_accuracy = 100 * correct_val / total_val
    val_accuracies.append(val_accuracy)

    print(f'Validation Accuracy: {val_accuracy:.2f}%')

    # Model testing phase
    correct_test = 0
    total_test = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()

    test_accuracy = 100 * correct_test / total_test
    test_accuracies.append(test_accuracy)

    print(f'Test Accuracy: {test_accuracy:.2f}%')


# Set save path for model weights
model_save_path = 'model_weights.pth'

# Save trained model parameters
torch.save(model.state_dict(), model_save_path)
print(f'Model weights saved to {model_save_path}')