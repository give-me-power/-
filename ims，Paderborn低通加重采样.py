import os
import numpy as np
from scipy.signal import butter, filtfilt, resample
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# ======================== 全局配置 ======================== #
# 通用参数
LOWPASS_CUTOFF = 6000  # 低通滤波截止频率（6kHz）
TARGET_SAMPLE_RATE = 12000  # 目标重采样率（统一到12kHz，可按需调整）

# 数据集路径配置（根据实际目录结构修改）
DATA_DIRS = {
    "Paderborn": {
        "input": "Paderborn_raw_data",  # Paderborn原始数据目录（npy文件）
        "output": "Paderborn_processed",  # 处理后保存目录
        "sample_rate": 64000,  # 原始采样率：64kHz
        # 类别映射（子文件夹名 → 输出类别名）
        "class_map": {
            "人工内圈故障": "Artificial_Inner",
            "人工外圈故障": "Artificial_Outer",
            "健康": "Health",
            "自然内圈故障": "Natural_Inner",
            "自然外圈故障": "Natural_Outer"
        }
    },
    "ims": {
        "input": "ims震动原始i数据",  # ims原始数据目录（npy文件）
        "output": "ims_processed",  # 处理后保存目录
        "sample_rate": 20000,  # 原始采样率：20kHz
        # 类别映射（子文件夹名 → 输出类别名）
        "class_map": {
            "inner": "Inner",
            "normal": "Normal",
            "outer": "Outer"
        }
    }
}

# ======================== 工具函数 ======================== #
def butter_lowpass(cutoff, fs, order=4):
    """设计Butterworth低通滤波器（零相位滤波用filtfilt）"""
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def apply_filter(signal, cutoff, fs, order=4):
    """对信号应用低通滤波（零相位滤波避免相位偏移）"""
    b, a = butter_lowpass(cutoff, fs, order=order)
    return filtfilt(b, a, signal)

def resample_signal(signal, original_fs, target_fs):
    """重采样信号到目标频率"""
    if original_fs == target_fs:
        return signal
    duration = len(signal) / original_fs
    target_len = int(duration * target_fs)
    return resample(signal, target_len)

def process_dataset(dataset_config):
    """处理单个数据集（Paderborn / ims）的主逻辑"""
    input_dir = dataset_config["input"]
    output_dir = dataset_config["output"]
    original_fs = dataset_config["sample_rate"]
    class_map = dataset_config["class_map"]

    # 创建输出根目录
    os.makedirs(output_dir, exist_ok=True)

    # 遍历所有类别子文件夹
    all_npy_files = []
    for class_folder in os.listdir(input_dir):
        class_full_path = os.path.join(input_dir, class_folder)
        # 跳过非文件夹
        if not os.path.isdir(class_full_path):
            continue
        # 获取映射后的类别名
        output_class = class_map.get(class_folder, "Unknown")
        # 遍历子文件夹中的.npy文件
        for filename in os.listdir(class_full_path):
            if filename.endswith(".npy"):
                file_path = os.path.join(class_full_path, filename)
                all_npy_files.append((file_path, output_class, output_dir, original_fs))

    # 并行处理所有文件
    with Pool(processes=cpu_count()) as pool:
        results = list(tqdm(
            pool.imap(process_single_file, all_npy_files),
            total=len(all_npy_files),
            desc=f"处理{input_dir}数据集"
        ))

    # 统计结果
    total = len(all_npy_files)
    success = sum(results)
    print(f"\n{input_dir} 数据集处理完成！")
    print(f"文件总数: {total} | 成功处理: {success} | 失败: {total - success}")
    print(f"输出目录: {os.path.abspath(output_dir)}\n")

def process_single_file(args):
    """处理单个.npy文件：加载→滤波→重采样→保存"""
    file_path, output_class, output_root, original_fs = args
    try:
        # 1. 加载原始信号
        raw_signal = np.load(file_path)
        if raw_signal.ndim != 1:
            raise ValueError("信号必须为1维数组")

        # 2. 低通滤波（6kHz）
        filtered_signal = apply_filter(raw_signal, LOWPASS_CUTOFF, original_fs)

        # 3. 重采样到目标频率
        resampled_signal = resample_signal(filtered_signal, original_fs, TARGET_SAMPLE_RATE)

        # 4. 保存处理后的数据
        # 构建保存路径：output_root / output_class / 文件名
        output_class_dir = os.path.join(output_root, output_class)
        os.makedirs(output_class_dir, exist_ok=True)
        filename = os.path.basename(file_path)
        save_path = os.path.join(output_class_dir, filename)
        np.save(save_path, resampled_signal)

        return 1  # 处理成功
    except Exception as e:
        print(f"处理失败: {file_path} → {str(e)}")
        return 0  # 处理失败

def main():
    """主函数：分别处理Paderborn和ims数据集"""
    # 处理Paderborn数据集
    process_dataset(DATA_DIRS["Paderborn"])
    # 处理ims数据集
    process_dataset(DATA_DIRS["ims"])

if __name__ == "__main__":
    main()