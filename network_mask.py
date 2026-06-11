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

# Set random seed for reproducibility
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(3407)

# Define data preprocessing pipeline
transform = transforms.Compose([
    transforms.ToTensor(),         # Convert data to tensor
    transforms.Normalize(mean=[0.5], std=[0.5])  # Normalization for single channel
])

# Total number of images used
image_N = 8000
n = image_N

# Load image paths and corresponding labels
root_dir = 'mask'
labels = np.load('label.npy')  # Load labels from npy file
labels = labels[0:image_N]

# Custom dataset class
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, labels, transform=None, n=None):
        self.root_dir = root_dir
        self.labels = labels
        self.transform = transform
        # Get all valid image file paths
        self.image_paths = sorted([os.path.join(root_dir, img) for img in os.listdir(root_dir) 
                                   if img.endswith(('.png', '.jpg', '.jpeg', '.npy'))])
        # Limit the number of samples if specified
        if n is not None:
            self.image_paths = self.image_paths[:n]
            self.labels = self.labels[:n]
            
    def __len__(self):
        # Return total number of samples
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load single sample by index
        img_path = self.image_paths[idx]
        image = np.load(img_path)  # Load image data from npy file
        image = image.astype("float32")
        label = self.labels[idx]
        
        # Apply data transformation
        if self.transform:
            image = self.transform(image)
        return image, label

# Initialize custom dataset
dataset = CustomDataset(root_dir=root_dir, labels=labels, transform=transform, n=n)

# Split dataset into train, validation and test sets
train_size = int(len(dataset) * 0.8)
test_size = int((len(dataset) - train_size) * 0.5)
print(train_size, test_size)
train_dataset, val_test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size * 2])
val_dataset, test_dataset = torch.utils.data.random_split(val_test_dataset, [test_size, test_size])

# Create data loaders for batch loading
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Build convolutional neural network model
class ConvNet(nn.Module):
    def __init__(self, num_classes=256):
        super(ConvNet, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # Input channel: 1
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        # Max pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 2 * 2, 512)  # Adjust input dimension for 16×16 input image
        self.fc2 = nn.Linear(512, num_classes)  # Output layer for 256 categories
        # Activation function
        self.relu = nn.ReLU()

    def forward(self, x):
        # Forward propagation
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 2 * 2)  # Flatten feature map
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Initialize model
model = ConvNet(num_classes=256)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Use GPU if available, otherwise use CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Lists to record accuracy results
train_accuracies = []
val_accuracies = []
test_accuracies = []

# Start model training
num_epochs = 20
train_loss = []
val_loss = []

for epoch in range(num_epochs):
    # Switch model to training mode
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    # Iterate over training batches
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()  # Clear gradient
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()  # Backward propagation
        optimizer.step()  # Update parameters
        running_loss += loss.item()

        # Calculate training accuracy
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
    
    # Record average training loss and accuracy
    train_loss.append(running_loss / len(train_loader))
    train_accuracy = 100 * correct_train / total_train
    train_accuracies.append(train_accuracy)

    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}, Train Accuracy: {train_accuracy:.2f}%')

    # Switch model to evaluation mode for validation
    model.eval()
    correct_val = 0
    total_val = 0
    running_loss = 0.0
    
    # Disable gradient computation during evaluation
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()
    
    # Record average validation loss and accuracy
    val_loss.append(running_loss / len(val_loader))
    val_accuracy = 100 * correct_val / total_val
    val_accuracies.append(val_accuracy)

    print(f'Validation Accuracy: {val_accuracy:.2f}%')

    # Evaluate model on test set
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

# Save trained model weights
torch.save(model.state_dict(), 'model_weights.pth')
print('Model weights saved to model_weights.pth')