import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class MNISTNet(nn.Module):
    """MNIST 분류를 위한 CNN 모델.
    Conv2d(3층) + BatchNorm + FC(2층) 구조.
    - 3개의 합성곱 층으로 점진적으로 특징을 추출
    - BatchNorm으로 학습 안정성 향상
    - 5x5, 3x3, 3x3 커널을 혼합 사용하여 다양한 스케일의 특징 포착
    """
    def __init__(self):
        super(MNISTNet, self).__init__()
        # 첫 번째 합성곱 블록: 1채널 -> 16채널 (5x5 커널로 넓은 수용 영역)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(16)
        # 두 번째 합성곱 블록: 16채널 -> 32채널
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        # 세 번째 합성곱 블록: 32채널 -> 64채널
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        # 28x28 -> pool -> 14x14 -> pool -> 7x7 -> pool -> 3x3, 64채널
        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # 블록 1: Conv(5x5) + BN + ReLU + Pool
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))   # (B, 16, 14, 14)
        # 블록 2: Conv(3x3) + BN + ReLU + Pool
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))   # (B, 32, 7, 7)
        # 블록 3: Conv(3x3) + BN + ReLU + Pool
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))   # (B, 64, 3, 3)
        x = self.dropout1(x)
        # Flatten 후 FC 레이어
        x = x.view(x.size(0), -1)                            # (B, 64*3*3)
        x = torch.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)                                      # (B, 10) logits
        return x


def train_mnist(epochs=5, batch_size=64, lr=0.001, save_path="mnist_model.pth"):
    """MNIST 모델 학습 함수.
    학습 완료 후 모델 가중치를 save_path에 저장한다.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MNIST] Training on {device}")

    # 데이터 로드 (0~1 범위로 정규화)
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = MNISTNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # 학습 루프
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # 에폭별 테스트 정확도 계산
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        acc = 100.0 * correct / total
        avg_loss = running_loss / len(train_loader)
        print(f"  Epoch {epoch}/{epochs} — Loss: {avg_loss:.4f}, Test Acc: {acc:.2f}%")

    # 모델 저장
    torch.save(model.state_dict(), save_path)
    print(f"[MNIST] Model saved to {save_path} (Accuracy: {acc:.2f}%)")

    return model


class CIFAR10Net(nn.Module):
    """CIFAR-10 분류를 위한 CNN 모델.
    Conv2d(4층) + BatchNorm + FC(2층) 구조.
    - CIFAR-10은 컬러(3채널) + 더 복잡한 이미지이므로 MNIST보다 깊은 구조 사용
    - 채널 수: 32 -> 64 -> 128 -> 256으로 점진적 증가
    - 각 블록에 Conv 2개씩 사용하여 더 풍부한 특징 추출
    """
    def __init__(self):
        super(CIFAR10Net, self).__init__()
        # 블록 1: 3채널 -> 32채널
        self.conv1a = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1a = nn.BatchNorm2d(32)
        self.conv1b = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1b = nn.BatchNorm2d(32)

        # 블록 2: 32채널 -> 64채널
        self.conv2a = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm2d(64)
        self.conv2b = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2b = nn.BatchNorm2d(64)

        # 블록 3: 64채널 -> 128채널
        self.conv3a = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(128)
        self.conv3b = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3b = nn.BatchNorm2d(128)

        # 블록 4: 128채널 -> 256채널
        self.conv4a = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4a = nn.BatchNorm2d(256)
        self.conv4b = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4b = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        # 32x32 -> pool -> 16x16 -> pool -> 8x8 -> pool -> 4x4 -> pool -> 2x2, 256채널
        self.fc1 = nn.Linear(256 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        # 블록 1: Conv x2 + Pool
        x = torch.relu(self.bn1a(self.conv1a(x)))              # (B, 32, 32, 32)
        x = self.pool(torch.relu(self.bn1b(self.conv1b(x))))   # (B, 32, 16, 16)
        x = self.dropout1(x)
        # 블록 2: Conv x2 + Pool
        x = torch.relu(self.bn2a(self.conv2a(x)))              # (B, 64, 16, 16)
        x = self.pool(torch.relu(self.bn2b(self.conv2b(x))))   # (B, 64, 8, 8)
        x = self.dropout1(x)
        # 블록 3: Conv x2 + Pool
        x = torch.relu(self.bn3a(self.conv3a(x)))              # (B, 128, 8, 8)
        x = self.pool(torch.relu(self.bn3b(self.conv3b(x))))   # (B, 128, 4, 4)
        x = self.dropout1(x)
        # 블록 4: Conv x2 + Pool
        x = torch.relu(self.bn4a(self.conv4a(x)))              # (B, 256, 4, 4)
        x = self.pool(torch.relu(self.bn4b(self.conv4b(x))))   # (B, 256, 2, 2)
        x = self.dropout1(x)
        # Flatten 후 FC 레이어
        x = x.view(x.size(0), -1)                              # (B, 256*2*2)
        x = torch.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)                                        # (B, 10) logits
        return x


def train_cifar10(epochs=30, batch_size=128, lr=0.001, save_path="cifar10_model.pth"):
    """CIFAR-10 모델 학습 함수.
    Data Augmentation(랜덤 크롭, 좌우 반전)을 적용하여 일반화 성능을 높인다.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CIFAR-10] Training on {device}")

    # 학습용: Data Augmentation 적용
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    # 테스트용: 변환 없이 원본 사용
    test_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = CIFAR10Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 학습률을 점진적으로 감소시켜 수렴 안정성 향상
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    # 학습 루프
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        # 에폭별 테스트 정확도 계산
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        acc = 100.0 * correct / total
        avg_loss = running_loss / len(train_loader)
        print(f"  Epoch {epoch}/{epochs} — Loss: {avg_loss:.4f}, Test Acc: {acc:.2f}%")

    # 모델 저장
    torch.save(model.state_dict(), save_path)
    print(f"[CIFAR-10] Model saved to {save_path} (Accuracy: {acc:.2f}%)")

    return model


if __name__ == "__main__":
    train_cifar10()
