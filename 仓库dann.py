import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.autograd import Function
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

# ======================== 配置参数 ======================== #
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
EPOCHS = 100
LR = 0.01
FEATURE_DIM = 128  # 特征提取器输出维度
NUM_CLASSES = 3  # 故障类别数（根据数据集调整，此处以3类为例）

# 数据集路径（对应之前划分的split_dir）
DATA_PATHS = {
    "source": "Paderborn_split",  # 源域数据集（有标签）
    "target": "ims_split"  # 目标域数据集（无标签，仅用测试集评估）
}


# ======================== 数据加载 ======================== #
class FaultDataset(Dataset):
    """故障诊断数据集类"""

    def __init__(self, data_dir, split="train"):
        self.split_dir = os.path.join(data_dir, split)
        self.samples = np.load(os.path.join(self.split_dir, "samples.npy"))
        self.labels = np.load(os.path.join(self.split_dir, "labels.npy"))

        # 转换为torch张量（适配模型输入）
        self.samples = torch.FloatTensor(self.samples).permute(0, 2, 1)  # 形状: [N, 1, 512]
        self.labels = torch.LongTensor(self.labels)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


def get_dataloaders(source_dir, target_dir):
    """获取源域和目标域的数据加载器"""
    # 源域：使用训练集（有标签）和测试集（评估源域性能）
    source_train_dataset = FaultDataset(source_dir, split="train")
    source_test_dataset = FaultDataset(source_dir, split="test")

    # 目标域：仅使用训练集（无标签，用于域适应）和测试集（评估迁移性能）
    target_train_dataset = FaultDataset(target_dir, split="train")
    target_test_dataset = FaultDataset(target_dir, split="test")

    # 构建DataLoader
    source_train_loader = DataLoader(
        source_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
    )
    source_test_loader = DataLoader(
        source_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
    )
    target_train_loader = DataLoader(
        target_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
    )
    target_test_loader = DataLoader(
        target_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
    )

    return source_train_loader, source_test_loader, target_train_loader, target_test_loader


# ======================== 无监督迁移模型（DANN） ======================== #
class FeatureExtractor(nn.Module):
    """特征提取器：提取源域和目标域的共享特征"""

    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.fc = nn.Linear(128 * 64, FEATURE_DIM)  # 512 → 64（3次池化）→ 特征维度128

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        return x


class Classifier(nn.Module):
    """分类器：对源域特征进行分类（目标域无标签，不参与训练）"""

    def __init__(self):
        super(Classifier, self).__init__()
        self.fc1 = nn.Linear(FEATURE_DIM, 64)
        self.fc2 = nn.Linear(64, NUM_CLASSES)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class DomainDiscriminator(nn.Module):
    """域鉴别器：区分特征来自源域还是目标域（对抗训练用）"""

    def __init__(self):
        super(DomainDiscriminator, self).__init__()
        self.fc1 = nn.Linear(FEATURE_DIM, 64)
        self.fc2 = nn.Linear(64, 1)  # 二分类：源域/目标域

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


class GradientReversalFunction(Function):
    """梯度反转层：DANN核心，反向传播时反转梯度符号"""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0):
        super(GradientReversalLayer, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)


class DANN(nn.Module):
    """无监督域适应模型（Domain-Adversarial Neural Network）"""

    def __init__(self):
        super(DANN, self).__init__()
        self.feature_extractor = FeatureExtractor()
        self.classifier = Classifier()
        self.domain_discriminator = DomainDiscriminator()
        self.grl = GradientReversalLayer()  # 梯度反转层

    def forward(self, x, alpha=1.0):
        features = self.feature_extractor(x)
        class_pred = self.classifier(features)

        # 域鉴别器输入经过梯度反转层
        self.grl.alpha = alpha
        domain_features = self.grl(features)
        domain_pred = self.domain_discriminator(domain_features)

        return class_pred, domain_pred


# ======================== 训练与评估 ======================== #
def train_dann(model, source_loader, target_loader, optimizer, epoch):
    """训练DANN模型"""
    model.train()
    total_loss = 0.0
    total_class_loss = 0.0
    total_domain_loss = 0.0

    # 迭代源域和目标域数据（按批次交替）
    iter_source = iter(source_loader)
    iter_target = iter(target_loader)
    num_batches = min(len(source_loader), len(target_loader))

    for _ in tqdm(range(num_batches), desc=f"Epoch {epoch + 1}/{EPOCHS}"):
        # 加载源域数据（有标签）
        source_data, source_label = next(iter_source)
        source_data, source_label = source_data.to(DEVICE), source_label.to(DEVICE)
        # 加载目标域数据（无标签）
        target_data, _ = next(iter_target)
        target_data = target_data.to(DEVICE)

        # 混合源域和目标域数据
        data = torch.cat((source_data, target_data), dim=0)
        # 域标签：源域=0，目标域=1
        domain_label = torch.cat(
            (torch.zeros(source_data.size(0)), torch.ones(target_data.size(0))),
            dim=0
        ).to(DEVICE).float()

        # 前向传播（alpha随训练进程调整，增强对抗性）
        alpha = 2.0 / (1.0 + np.exp(-10.0 * epoch / EPOCHS)) - 1.0
        class_pred, domain_pred = model(data, alpha)

        # 计算损失
        class_loss = F.cross_entropy(class_pred[:source_data.size(0)], source_label)
        domain_loss = F.binary_cross_entropy(domain_pred.squeeze(), domain_label)
        loss = class_loss + domain_loss  # 总损失=分类损失+域对抗损失

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 累计损失
        total_loss += loss.item()
        total_class_loss += class_loss.item()
        total_domain_loss += domain_loss.item()

    # 计算平均损失
    avg_loss = total_loss / num_batches
    avg_class_loss = total_class_loss / num_batches
    avg_domain_loss = total_domain_loss / num_batches
    print(f"训练损失: 总损失={avg_loss:.4f}, 分类损失={avg_class_loss:.4f}, 域损失={avg_domain_loss:.4f}")
    return avg_loss


def evaluate(model, test_loader, dataset_name):
    """评估模型在测试集上的性能"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(DEVICE), label.to(DEVICE)
            class_pred, _ = model(data)
            _, predicted = torch.max(class_pred.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

    acc = 100.0 * correct / total
    print(f"{dataset_name} 测试准确率: {acc:.2f}%")
    return acc


# ======================== 主函数 ======================== #
def main():
    # 加载数据
    source_train_loader, source_test_loader, target_train_loader, target_test_loader = get_dataloaders(
        DATA_PATHS["source"], DATA_PATHS["target"]
    )

    # 初始化模型、优化器
    model = DANN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 记录准确率
    source_acc_list = []
    target_acc_list = []

    # 训练与评估
    for epoch in range(EPOCHS):
        # 训练
        train_dann(model, source_train_loader, target_train_loader, optimizer, epoch)

        # 评估（每5个epoch评估一次）
        if (epoch + 1) % 5 == 0:
            print("\n评估结果:")
            source_acc = evaluate(model, source_test_loader, "源域")
            target_acc = evaluate(model, target_test_loader, "目标域")
            source_acc_list.append(source_acc)
            target_acc_list.append(target_acc)
            print("-" * 50)

    # 绘制准确率曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(5, EPOCHS + 1, 5), source_acc_list, label="Source Domain Acc")
    plt.plot(range(5, EPOCHS + 1, 5), target_acc_list, label="Target Domain Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("DANN Transfer Learning Performance")
    plt.legend()
    plt.savefig("transfer_accuracy.png")
    plt.show()

    # 保存模型
    torch.save(model.state_dict(), "dann_fault_diagnosis.pth")
    print("模型保存完成: dann_fault_diagnosis.pth")


if __name__ == "__main__":
    main()