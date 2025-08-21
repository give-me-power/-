import numpy as np
import os
from scipy.io import loadmat
from scipy.signal import resample, butter, filtfilt  # 新增滤波器相关工具
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# 配置参数（MFPT数据集）
SAMPLE_RATE_HIGH = 97656  # 基准条件和3种外圈故障的原始采样率
SAMPLE_RATE_LOW = 48828   # 7种外圈和7种内圈故障的原始采样率
TARGET_SAMPLE_RATE = 12000  # 目标重采样率：20kHz
LOWPASS_CUTOFF = 6000      # 低通滤波截止频率：6kHz

# 路径配置
INPUT_DIR = "data_yuan/mfpt"  # MFPT原始数据根目录
OUTPUT_DIR = "MFPT_time_domain"  # 处理后数据保存目录（仅时域）

# 类别映射规则（二级文件夹名称 -> 输出类别名）
CLASS_MAPPING = {
    "1 - Three Baseline Conditions": "Baseline",
    "2 - Three Outer Race Fault Conditions": "Outer_Race_3",
    "3 - Seven More Outer Race Fault Conditions": "Outer_Race_7",
    "4 - Seven Inner Race Fault Conditions": "Inner_Race_7"
}


def butter_lowpass(cutoff, fs, order=4):
    """设计Butterworth低通滤波器"""
    nyquist = 0.5 * fs  # 奈奎斯特频率
    normal_cutoff = cutoff / nyquist  # 归一化截止频率
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def apply_lowpass_filter(signal, cutoff, fs, order=4):
    """对信号应用低通滤波（使用零相位滤波避免相位偏移）"""
    b, a = butter_lowpass(cutoff, fs, order=order)
    filtered_signal = filtfilt(b, a, signal)  # filtfilt实现零相位滤波
    return filtered_signal


def get_class_by_folder(folder_name):
    """通过二级文件夹名称获取类别"""
    return CLASS_MAPPING.get(folder_name, "Unknown")


def load_mfpt_mat(file_path):
    """加载MFPT数据集的.mat文件，提取gs字段中的振动数据"""
    try:
        # 加载mat文件，保持原始结构
        data = loadmat(file_path, struct_as_record=False, squeeze_me=True)

        # 遍历文件中的变量，寻找包含gs字段的结构体
        for var_name in data:
            # 跳过系统变量
            if var_name.startswith('__'):
                continue

            var_data = data[var_name]
            # 检查是否为结构体且包含gs字段
            if hasattr(var_data, 'gs'):
                # 提取gs字段数据并确保为一维数组
                gs_data = var_data.gs
                if isinstance(gs_data, np.ndarray) and gs_data.ndim == 1:
                    return gs_data.flatten()

        # 如果未找到gs字段
        raise ValueError(f"文件 {file_path} 中未找到包含gs字段的结构体")

    except Exception as e:
        print(f"加载 {file_path} 失败: {str(e)}")
        return None


def resample_signal(signal, original_fs, target_fs):
    """重采样信号到目标频率"""
    if original_fs == target_fs:
        return signal
    duration = len(signal) / original_fs
    target_len = int(duration * target_fs)
    return resample(signal, target_len)


def save_time_domain_data(signal, class_name, file_basename, output_root):
    """仅保存滤波和重采样后的时域数据"""
    output_dir = os.path.join(output_root, class_name)
    os.makedirs(output_dir, exist_ok=True)

    # 保存时域数据（命名格式调整为突出滤波处理）
    time_path = os.path.join(output_dir, f"{file_basename}_filtered_resampled.npy")
    np.save(time_path, signal)


def process_file(args):
    """处理单个.mat文件的流程：加载 -> 低通滤波 -> 重采样 -> 保存"""
    file_path, output_root = args

    # 获取二级文件夹名称（用于判断类别和原始采样率）
    parent_folder = os.path.basename(os.path.dirname(file_path))
    class_name = get_class_by_folder(parent_folder)
    if class_name == "Unknown":
        return 0

    # 加载原始振动数据
    raw_signal = load_mfpt_mat(file_path)
    if raw_signal is None:
        return 0

    # 根据文件夹判断原始采样率
    if parent_folder in ["1 - Three Baseline Conditions", "2 - Three Outer Race Fault Conditions"]:
        original_fs = SAMPLE_RATE_HIGH
    else:
        original_fs = SAMPLE_RATE_LOW

    # 步骤1：应用6kHz低通滤波（使用原始采样率计算滤波器参数）
    filtered_signal = apply_lowpass_filter(
        signal=raw_signal,
        cutoff=LOWPASS_CUTOFF,
        fs=original_fs,
        order=4  # 4阶Butterworth滤波器
    )

    # 步骤2：重采样到目标频率
    resampled_signal = resample_signal(
        signal=filtered_signal,
        original_fs=original_fs,
        target_fs=TARGET_SAMPLE_RATE
    )

    if len(resampled_signal) == 0:
        print(f"{file_path} 处理后数据为空")
        return 0

    # 保存处理后的时域数据
    file_basename = os.path.splitext(os.path.basename(file_path))[0]
    save_time_domain_data(resampled_signal, class_name, file_basename, output_root)
    return 1


def main():
    """主流程：遍历文件、并行处理"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 遍历所有.mat文件（仅处理指定二级文件夹）
    all_mat_files = []
    for root, dirs, files in os.walk(INPUT_DIR):
        current_folder = os.path.basename(root)
        if current_folder in CLASS_MAPPING:  # 只处理映射表中的二级文件夹
            for f in files:
                if f.endswith(".mat"):
                    file_path = os.path.join(root, f)
                    all_mat_files.append((file_path, OUTPUT_DIR))

    # 并行处理（使用CPU核心数）
    with Pool(processes=cpu_count()) as pool:
        results = list(tqdm(
            pool.map(process_file, all_mat_files),
            total=len(all_mat_files),
            desc="处理进度"
        ))

    # 统计结果
    total = len(all_mat_files)
    success = sum(results)
    print(f"\n处理完成！")
    print(f"总文件数: {total}，成功处理: {success}，失败: {total - success}")
    print(f"输出目录: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()