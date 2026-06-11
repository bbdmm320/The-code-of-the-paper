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

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(3407)

# 定义数据预处理
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # 调整图片大小为128×128
    transforms.Grayscale(num_output_channels=1),  # 转换为灰度图
    transforms.ToTensor(),         # 转换为张量
    transforms.Normalize(mean=[0.5], std=[0.5])  # 标准化（单通道）
])

# 加载图片路径和标签
root_dir = r'e:\fmy\paper\communication2\c2\image\Supplementary\network\speckle\image'
labels = np.load(r'e:\fmy\paper\communication2\c2\data\PCA\label.npy')  # 假设标签存储在labels.npy中
##labels=labels[0:8000]

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, labels, transform=None, n=None):
        self.root_dir = root_dir
        self.labels = labels
        self.transform = transform
        self.image_paths = sorted([os.path.join(root_dir, img) for img in os.listdir(root_dir) if img.endswith(('.png', '.jpg', '.jpeg'))])
        if n is not None:
            self.image_paths = self.image_paths[:n]  # 只取前N张图片
            self.labels = self.labels[:n]  # 对应的标签也只取前N个

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')  # 转换为灰度图
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

n = 8000  # 你想要取的图片数量

# 创建自定义数据集
dataset = CustomDataset(root_dir=root_dir, labels=labels, transform=transform, n=n)

# 划分数据集
train_size = int(len(dataset) * 0.8)
val_size = int((len(dataset) - train_size) * 0.5)
test_size = len(dataset) - train_size - val_size
print(train_size, val_size, test_size)
train_dataset, val_test_dataset = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
val_dataset, test_dataset = torch.utils.data.random_split(val_test_dataset, [val_size, test_size])

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 构建卷积神经网络
class ConvNet(nn.Module):
    def __init__(self, num_classes=256):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # 输入通道为1
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(128 * 16 * 16, 512)  # 128×16×16是经过卷积和池化后的特征图大小
        self.fc2 = nn.Linear(512, num_classes)  # 输出层调整为256个类别
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 16 * 16)  # 展平特征图
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 初始化模型
model = ConvNet(num_classes=256)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 将模型移动到设备上
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# 初始化准确率记录列表
train_accuracies = []
val_accuracies = []
test_accuracies = []

# 训练模型
num_epochs = 100
train_loss=[]
test_loss=[]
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

        # 计算训练集准确率
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
    train_loss.append(running_loss/len(train_loader))
    train_accuracy = 100 * correct_train / total_train
    train_accuracies.append(train_accuracy)

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Train Accuracy: {train_accuracy:.2f}%')

    # 验证模型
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
    test_loss.append(running_loss/len(test_loader))
    val_accuracy = 100 * correct_val / total_val
    val_accuracies.append(val_accuracy)

    print(f'Validation Accuracy: {val_accuracy:.2f}%')

    # 测试模型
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

# 绘制准确率曲线
import matplotlib.pyplot as plt

# 绘制准确率曲线
epochs = range(1, num_epochs + 1)

plt.figure(figsize=(10, 6))
plt.plot(epochs, train_accuracies, 'r', label='Training Accuracy')
plt.plot(epochs, val_accuracies, 'g', label='Validation Accuracy')
plt.plot(epochs, test_accuracies, 'b', label='Test Accuracy')

plt.title('Training, Validation, and Test Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)

# 保存图像
save_path = 'accuracy_curves.png'  # 指定保存路径
plt.savefig(save_path)
print(f'Accuracy curves saved to {save_path}')
np.savetxt("train_accuracies.txt",np.array(train_accuracies))
np.savetxt("val_accuracies.txt",np.array(val_accuracies))
np.savetxt("test_accuracies.txt",np.array(test_accuracies))
np.savetxt("train_accuracies.txt",np.array(train_accuracies))
np.savetxt("train_loss.txt",np.array(train_loss))
np.savetxt("val_loss.txt",np.array(test_loss))
# 指定保存路径
model_save_path = 'model_weights.pth'

# 保存模型权重
torch.save(model.state_dict(), model_save_path)
print(f'Model weights saved to {model_save_path}')
# 显示图像
plt.show()
