import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm
import logging
import argparse
import matplotlib.pyplot as plt
from glob import glob

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("filter_dataset.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

def analyze_mask(mask_path, threshold_ratio=0.005, visualize=False, output_dir=None):
    """
    分析掩码图像质量，判断是否应该保留
    
    Args:
        mask_path (str): 掩码文件路径
        threshold_ratio (float): 前景像素占比阈值，低于此值被视为低质量掩码
        visualize (bool): 是否可视化过滤结果
        output_dir (str): 可视化输出目录
        
    Returns:
        tuple: (是否保留, 前景像素占比)
    """
    # 读取掩码图像
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        logger.warning(f"无法读取掩码文件: {mask_path}")
        return False, 0
    
    # 计算前景像素占比
    total_pixels = mask.shape[0] * mask.shape[1]
    foreground_pixels = np.sum(mask > 0)
    foreground_ratio = foreground_pixels / total_pixels
    
    # 判断是否应该保留
    keep = foreground_ratio >= threshold_ratio
    
    # 记录分析结果
    filename = os.path.basename(mask_path)
    status = "保留" if keep else "过滤"
    logger.info(f"分析 {filename}: 前景像素比例 {foreground_ratio:.6f} ({foreground_pixels}/{total_pixels}) - {status}")
    
    # 可视化分析结果
    if visualize and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        plt.figure(figsize=(10, 5))
        
        # 显示掩码图像
        plt.subplot(1, 2, 1)
        plt.imshow(mask, cmap='gray')
        plt.title(f"掩码图像: {os.path.basename(mask_path)}")
        plt.colorbar()
        
        # 显示直方图
        plt.subplot(1, 2, 2)
        plt.hist(mask.flatten(), bins=256, range=[0, 256], color='blue')
        plt.axvline(x=0, color='r', linestyle='--')
        plt.title(f"前景比例: {foreground_ratio:.4f}\n状态: {status}")
        plt.xlabel("像素值")
        plt.ylabel("像素数量")
        
        # 保存图像
        category = "kept" if keep else "filtered"
        vis_dir = os.path.join(output_dir, category)
        os.makedirs(vis_dir, exist_ok=True)
        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, f"{os.path.splitext(filename)[0]}_analysis.png"))
        plt.close()
    
    return keep, foreground_ratio

def get_corresponding_files(mask_path, data_dir, dataset_type):
    """
    获取与给定掩码文件对应的图像和标签文件路径
    
    Args:
        mask_path (str): 掩码文件路径
        data_dir (str): 数据集根目录
        dataset_type (str): 数据集类型（train或test）
        
    Returns:
        tuple: (图像文件路径, 标签文件路径)
    """
    # 获取掩码文件名
    mask_filename = os.path.basename(mask_path)
    
    # 从掩码文件名中提取基本文件名（去掉"_target"后缀）
    base_filename = mask_filename.replace("_target.png", "")
    
    # 构建对应的图像和标签文件路径
    image_path = os.path.join(data_dir, dataset_type, "images", f"{base_filename}.png")
    label_path = os.path.join(data_dir, dataset_type, "labels", f"{base_filename}.json")
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        logger.warning(f"对应的图像文件不存在: {image_path}")
        image_path = None
        
    if not os.path.exists(label_path):
        logger.warning(f"对应的标签文件不存在: {label_path}")
        label_path = None
    
    return image_path, label_path

def find_directory(base_dir, possible_names):
    """
    在给定目录中查找可能的子目录名称
    
    Args:
        base_dir (str): 基础目录
        possible_names (list): 可能的子目录名称列表
        
    Returns:
        str: 找到的目录路径，如果没找到则返回None
    """
    for name in possible_names:
        path = os.path.join(base_dir, name)
        if os.path.exists(path) and os.path.isdir(path):
            logger.info(f"找到目录: {path}")
            return path
    
    # 输出所有可能的路径用于调试
    logger.warning(f"在 {base_dir} 下未找到任何目标目录，尝试查找的目录有: {possible_names}")
    # 列出base_dir下的所有内容用于调试
    if os.path.exists(base_dir):
        contents = os.listdir(base_dir)
        logger.info(f"{base_dir} 目录下的内容: {contents}")
    else:
        logger.warning(f"目录 {base_dir} 不存在")
    
    return None

def filter_dataset(data_dir, output_dir, threshold_ratio=0.005, visualize=False):
    """
    过滤数据集，移除掩码全黑或白点很少的样本
    
    Args:
        data_dir (str): 数据集根目录
        output_dir (str): 过滤后的数据集输出目录
        threshold_ratio (float): 前景像素占比阈值，低于此值被视为低质量掩码
        visualize (bool): 是否可视化过滤结果
    """
    # 显示输入参数用于调试
    logger.info(f"数据目录: {data_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"阈值: {threshold_ratio}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 统计信息
    total_masks = 0
    kept_count = 0
    filtered_count = 0
    
    # 为可视化创建目录
    vis_dir = os.path.join(output_dir, "visualizations") if visualize else None
    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
    
    # 处理train和test目录
    for dataset_type in ["train", "test"]:
        # 构建数据集类型基础目录
        dataset_base_dir = os.path.join(data_dir, dataset_type)
        if not os.path.exists(dataset_base_dir):
            logger.warning(f"数据集目录不存在: {dataset_base_dir}")
            continue
            
        # 查找目标目录
        possible_target_dirs = [
            "targets",                 # 标准结构: train/targets
            f"{dataset_type}_targets", # 特殊结构: train/train_targets 
            "target",                  # 可能的变体
            "masks"                    # 另一个可能的名称
        ]
        
        target_dir = find_directory(dataset_base_dir, possible_target_dirs)
        if target_dir is None:
            logger.warning(f"未找到 {dataset_type} 数据集的目标目录，跳过")
            continue
        
        # 创建输出子目录
        output_images_dir = os.path.join(output_dir, dataset_type, "images")
        output_labels_dir = os.path.join(output_dir, dataset_type, "labels")
        output_targets_dir = os.path.join(output_dir, dataset_type, "targets")
        
        os.makedirs(output_images_dir, exist_ok=True)
        os.makedirs(output_labels_dir, exist_ok=True)
        os.makedirs(output_targets_dir, exist_ok=True)
        
        # 获取所有掩码文件
        mask_files = [f for f in os.listdir(target_dir) if f.endswith('.png')]
        logger.info(f"在 {target_dir} 中找到 {len(mask_files)} 个掩码文件")
        total_masks += len(mask_files)
        
        # 分析并过滤掩码
        for mask_file in tqdm(mask_files, desc=f"过滤 {dataset_type} 数据集"):
            mask_path = os.path.join(target_dir, mask_file)
            
            # 分析掩码质量
            keep, ratio = analyze_mask(mask_path, threshold_ratio, visualize, vis_dir)
            
            if keep:
                # 获取对应的图像和标签文件
                image_path, label_path = get_corresponding_files(mask_path, data_dir, dataset_type)
                
                # 复制掩码文件
                shutil.copy2(mask_path, output_targets_dir)
                
                # 复制图像文件（如果存在）
                if image_path and os.path.exists(image_path):
                    shutil.copy2(image_path, output_images_dir)
                
                # 复制标签文件（如果存在）
                if label_path and os.path.exists(label_path):
                    shutil.copy2(label_path, output_labels_dir)
                
                kept_count += 1
            else:
                filtered_count += 1
    
    # 输出统计信息
    logger.info(f"===== 过滤完成 =====")
    logger.info(f"总共样本: {total_masks}")
    # 防止除零错误
    if total_masks > 0:
        logger.info(f"保留样本: {kept_count} ({kept_count/total_masks*100:.2f}%)")
        logger.info(f"过滤样本: {filtered_count} ({filtered_count/total_masks*100:.2f}%)")
    else:
        logger.info(f"保留样本: {kept_count} (0.00%)")
        logger.info(f"过滤样本: {filtered_count} (0.00%)")
    logger.info(f"已保存过滤后的数据集到: {output_dir}")

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="过滤掩码全黑或白点很少的样本")
    parser.add_argument("--data_dir", type=str, default=".", help="数据集根目录")
    parser.add_argument("--output_dir", type=str, default="filtered_dataset", help="过滤后的数据集输出目录")
    parser.add_argument("--threshold", type=float, default=0.005, help="前景像素占比阈值，低于此值被视为低质量掩码")
    parser.add_argument("--visualize", action="store_true", help="是否可视化过滤结果")
    args = parser.parse_args()
    
    # 过滤数据集
    filter_dataset(args.data_dir, args.output_dir, args.threshold, args.visualize)

if __name__ == "__main__":
    main() 