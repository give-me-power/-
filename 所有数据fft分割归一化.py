import os
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# ======================== 全局配置 ======================== #
SIGNAL_SIZE = 1024  # 窗口大小
STEP_SIZE = SIGNAL_SIZE // 2  # 步长为窗口一半
NORM_TYPE = "mean-std"  # 均值方差归一化类型

# 数据集配置（仅处理已滤波重采样的数据）
DATA_DIRS = {
    "Paderborn": {
        "processed_dir": "data_lvbo_chongcaiy/Paderborn_processed",  # 已完成滤波重采样的数据目录
        "output_dir": "Paderborn_fft_half_step",
        "class_map": {
            "Artificial_Inner": "Artificial_Inner",
            "Artificial_Outer": "Artificial_Outer",
            "Health": "Health",
            "Natural_Inner": "Natural_Inner",
            "Natural_Outer": "Natural_Outer"
        }
    },
    "ims": {
        "processed_dir": "data_lvbo_chongcaiy/ims_processed",
        "output_dir": "ims_fft_half_step",
        "class_map": {
            "Inner": "Inner",
            "Normal": "Normal",
            "Outer": "Outer"
        }
    },
    "MFPT_time_domain": {
        "processed_dir": "data_lvbo_chongcaiy/MFPT_time_domain",
        "output_dir": "MFPT_fft_half_step",
        "class_map": {
            "Baseline": "Baseline",
            "Inner_Race_7": "Inner_Race_7",
            "Inner_Race_3": "Inner_Race_3",
            "Outer_Race_7": "Outer_Race_7"
        }
    }
}


# ======================== 工具函数 ======================== #
def normalize_signal(seq, norm_type="mean-std"):
    """均值方差归一化"""
    if norm_type == "mean-std":
        return (seq - seq.mean()) / (seq.std() + 1e-8)  # 加小值避免除零
    else:
        raise ValueError(f"不支持的归一化类型: {norm_type}")


def process_window(window):
    """对单个窗口进行FFT和归一化"""
    # FFT变换
    fft_result = np.fft.fft(window)
    fft_abs = np.abs(fft_result) / len(window)  # 幅度归一化
    fft_half = fft_abs[:int(len(fft_abs) / 2)]  # 取前半部分（对称特性）
    fft_reshaped = fft_half.reshape(-1, 1)  # 转换为(512, 1)的二维数组
    return normalize_signal(fft_reshaped, NORM_TYPE)


# ======================== 单文件处理 ======================== #
def process_single_file(args):
    """处理单个已滤波重采样的文件：窗口分割+FFT+归一化"""
    file_path, class_name, output_class_dir = args
    try:
        # 加载已处理的信号（已完成滤波和重采样）
        signal = np.load(file_path)
        if signal.ndim != 1:
            raise ValueError("信号必须为1维数组")

        # 窗口分割（步长为窗口一半）
        start = 0
        end = SIGNAL_SIZE
        window_count = 0
        base_name = os.path.splitext(os.path.basename(file_path))[0]

        while end <= len(signal):
            # 截取窗口
            window = signal[start:end]

            # 处理窗口（FFT+归一化）
            processed_window = process_window(window)

            # 保存处理后的窗口
            save_path = os.path.join(output_class_dir, f"{base_name}_win{window_count}.npy")
            np.save(save_path, processed_window)

            # 移动窗口
            start += STEP_SIZE
            end += STEP_SIZE
            window_count += 1

        return window_count  # 返回生成的样本数
    except Exception as e:
        print(f"处理失败: {file_path} → {str(e)}")
        return 0


# ======================== 数据集处理 ======================== #
def process_dataset(dataset_config):
    """处理单个数据集（已滤波重采样）"""
    processed_dir = dataset_config["processed_dir"]
    output_dir = dataset_config["output_dir"]
    class_map = dataset_config["class_map"]

    # 创建输出根目录
    os.makedirs(output_dir, exist_ok=True)

    # 遍历所有类别
    for class_name in class_map.keys():
        class_input_dir = os.path.join(processed_dir, class_name)
        if not os.path.isdir(class_input_dir):
            print(f"警告: 类别目录不存在 - {class_input_dir}")
            continue

        # 创建当前类别输出目录
        class_output_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_output_dir, exist_ok=True)

        # 获取该类别下的所有npy文件
        npy_files = [
            os.path.join(class_input_dir, f)
            for f in os.listdir(class_input_dir)
            if f.endswith(".npy")
        ]

        if not npy_files:
            print(f"警告: 类别 {class_name} 下没有找到npy文件")
            continue

        # 准备多进程参数
        tasks = [(file_path, class_name, class_output_dir) for file_path in npy_files]

        # 多进程处理文件
        with Pool(processes=cpu_count()) as pool:
            results = list(tqdm(
                pool.imap(process_single_file, tasks),
                total=len(tasks),
                desc=f"处理 {class_name} 类别"
            ))

        # 统计结果
        total_windows = sum(results)
        print(f"类别 {class_name} 处理完成: {len(npy_files)} 个文件 → {total_windows} 个样本")

    print(f"\n数据集 {processed_dir} 处理完成，结果保存至: {os.path.abspath(output_dir)}\n")


# ======================== 主函数 ======================== #
def main():
    # 处理所有数据集
    for dataset_name in DATA_DIRS:
        process_dataset(DATA_DIRS[dataset_name])


if __name__ == "__main__":
    main()
