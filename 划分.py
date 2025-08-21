import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ======================== 配置参数 ======================== #
TEST_SIZE = 0.2  # 测试集占比
RANDOM_STATE = 42  # 随机种子（保证划分可复现）
MAX_SAMPLES_PER_CLASS = 2000  # 每个类别的样本数量上限
DATA_DIRS = {
    "Paderborn": {
        "processed_fft_dir": "Paderborn_fft_half_step",  # 已完成FFT处理的数据目录
        "split_dir": "Paderborn_split",  # 划分后保存目录
        "class_map": {
            "Artificial_Inner": 1,
            "Artificial_Outer": 2,
            "Health": 0,
           # "Natural_Inner": 3,
         #   "Natural_Outer": 4
        }
    },
    "ims": {
        "processed_fft_dir": "ims_fft_half_step",
        "split_dir": "ims_split",
        "class_map": {
            "Inner": 1,
            "Normal": 0,
            "Outer": 2
        }
    },
    "MFPT_time_domain": {
        "processed_fft_dir": "MFPT_fft_half_step",
        "split_dir": "MFPT_split",
        "class_map": {
            "Baseline": 0,
            "Inner_Race_7": 1,
           # "Inner_Race_3": 2,
            "Outer_Race_7": 2
        }
    }
}


# ======================== 数据划分函数 ======================== #
def load_class_data(fft_dir, class_name):
    """加载单个类别的所有样本数据，并截断到上限"""
    class_dir = os.path.join(fft_dir, class_name)
    if not os.path.isdir(class_dir):
        print(f"警告: 类别目录不存在 - {class_dir}")
        return [], []

    samples = []
    labels = []
    # 遍历类别目录下所有npy文件，限制数量不超过上限
    for filename in tqdm(os.listdir(class_dir), desc=f"加载 {class_name} 数据"):
        if len(samples) >= MAX_SAMPLES_PER_CLASS:
            break  # 达到上限后停止加载
        if filename.endswith(".npy"):
            file_path = os.path.join(class_dir, filename)
            sample = np.load(file_path)
            samples.append(sample)
            labels.append(class_name)  # 先存类别名，后续转数字标签

    # 打印截断信息
    total_available = len(os.listdir(class_dir))
    actual_loaded = len(samples)
    if actual_loaded < total_available:
        print(f"提示: {class_name} 类别样本数超过上限({total_available} → 截断为 {actual_loaded})")
    return samples, labels


def split_dataset(dataset_config):
    """按类别分层划分训练集和测试集（限制每个类别样本上限）"""
    fft_dir = dataset_config["processed_fft_dir"]
    split_dir = dataset_config["split_dir"]
    class_map = dataset_config["class_map"]
    class_names = class_map.keys()

    # 创建划分结果保存目录
    os.makedirs(split_dir, exist_ok=True)
    train_dir = os.path.join(split_dir, "train")
    test_dir = os.path.join(split_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # 汇总所有类别数据（每个类别已截断到上限）
    all_samples = []
    all_labels = []
    for class_name in class_names:
        samples, labels = load_class_data(fft_dir, class_name)
        all_samples.extend(samples)
        all_labels.extend(labels)

    # 转换标签为数字（与仓库保持一致）
    all_labels = [class_map[name] for name in all_labels]

    # 用DataFrame包装便于划分
    data_df = pd.DataFrame({
        "sample": all_samples,
        "label": all_labels
    })

    # 按类别分层划分（stratify保证训练/测试集类别比例一致）
    train_df, test_df = train_test_split(
        data_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data_df["label"]
    )

    # 保存训练集
    train_samples = np.array(train_df["sample"].tolist())
    train_labels = np.array(train_df["label"].tolist())
    np.save(os.path.join(train_dir, "samples.npy"), train_samples)
    np.save(os.path.join(train_dir, "labels.npy"), train_labels)

    # 保存测试集
    test_samples = np.array(test_df["sample"].tolist())
    test_labels = np.array(test_df["label"].tolist())
    np.save(os.path.join(test_dir, "samples.npy"), test_samples)
    np.save(os.path.join(test_dir, "labels.npy"), test_labels)

    # 打印划分结果
    print(f"\n{fft_dir} 数据集划分完成:")
    print(f"总样本数: {len(all_samples)} (每个类别≤{MAX_SAMPLES_PER_CLASS})")
    print(f"训练集: {len(train_df)} 样本 (类别分布: {dict(pd.Series(train_labels).value_counts())})")
    print(f"测试集: {len(test_df)} 样本 (类别分布: {dict(pd.Series(test_labels).value_counts())})")
    print(f"结果保存至: {os.path.abspath(split_dir)}\n")


# ======================== 主函数 ======================== #
def main():
    for dataset_name in DATA_DIRS:
        split_dataset(DATA_DIRS[dataset_name])


if __name__ == "__main__":
    main()