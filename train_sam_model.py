import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
from PIL import Image
import json
import logging
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
from pycocotools import mask as mask_utils
from datetime import datetime
import argparse

# 创建日志文件夹
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)


# 添加日志过滤器以忽略某些警告消息
class WarningFilter(logging.Filter):
    def filter(self, record):
        # 过滤掉包含以下文本的警告消息
        ignore_patterns = [
            "没有前景像素",
            "没有对应的掩码数据",
            "中没有有效的输入",
            "批次中没有掩码数据",
            "批次 ",
            "警告: Dice得分计算异常",
            "警告: Focal Loss计算异常"
        ]
        if record.levelno == logging.WARNING:
            message = record.getMessage()
            for pattern in ignore_patterns:
                if pattern in message:
                    return False
        return True


# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, f"sam_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()
# 应用过滤器
logger.addFilter(WarningFilter())


# 自定义collate_fn函数，用于处理不同大小的掩码
def sam_collate_fn(batch):
    """
    自定义批处理函数，处理不同数量的掩码

    Args:
        batch: 批次数据列表

    Returns:
        合并后的批次字典
    """
    # 检查批次是否为空
    if len(batch) == 0:
        return {}

    # 初始化结果字典
    result = {
        "image": [],
        "masks": [],
        "prompts": [],
        "prompt_labels": [],
        "image_path": []
    }

    # 获取批次中最大的掩码数量
    max_masks = max([item["masks"].shape[0] for item in batch])

    # 收集每个样本的数据
    for item in batch:
        # 处理图像
        result["image"].append(item["image"])

        # 处理掩码 - 填充到相同大小
        masks = item["masks"]
        if masks.shape[0] < max_masks:
            # 创建填充掩码
            padding = torch.zeros((max_masks - masks.shape[0], masks.shape[1], masks.shape[2]),
                                  dtype=masks.dtype, device=masks.device)
            # 连接掩码
            masks = torch.cat([masks, padding], dim=0)
        result["masks"].append(masks)

        # 处理提示点
        result["prompts"].append(item["prompts"])

        # 处理提示标签（如果存在）
        if "prompt_labels" in item and item["prompt_labels"] is not None:
            result["prompt_labels"].append(item["prompt_labels"])
        else:
            # 如果没有标签，添加None以保持长度一致
            result["prompt_labels"].append(None)

        # 处理图像路径
        result["image_path"].append(item["image_path"])

    # 将列表转换为张量（除非是字符串列表）
    result["image"] = torch.stack(result["image"])
    result["masks"] = torch.stack(result["masks"])

    # 对于提示点，保持列表形式，不要尝试堆叠
    # 代码注释：之前这里尝试堆叠形状不一的提示点导致警告

    return result


class SAMDataset(Dataset):
    def __init__(self, image_dir, label_dir, target_dir=None, transform=None, prompt_type="point"):
        """
        SAM数据集加载器

        Args:
            image_dir (str): 图像目录路径
            label_dir (str): 标签目录路径
            target_dir (str): 目标掩码目录路径（可选）
            transform: 图像转换
            prompt_type (str): 提示类型 ("point", "box", "mask")
        """
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.target_dir = target_dir
        self.transform = transform
        self.prompt_type = prompt_type

        # 查找所有图像文件
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        self.image_files.sort()

        logger.info(f"找到 {len(self.image_files)} 张图像")

        # 诊断模式：打印10个掩码文件名称，检查命名格式
        if self.target_dir and os.path.exists(self.target_dir):
            mask_files = os.listdir(self.target_dir)[:10]
            logger.info(f"掩码目录中的前10个文件: {mask_files}")

        # 预先过滤掉没有对应掩码或标签的图像
        valid_images = []
        for img_file in self.image_files:
            img_base = os.path.splitext(img_file)[0]
            # 检查标签文件
            label_file = os.path.join(self.label_dir, f"{img_base}.json")

            # 检查目标掩码文件（尝试多种格式）
            has_mask = False
            if self.target_dir:
                # 尝试多种掩码文件命名格式
                possible_mask_names = [
                    f"{img_base}_target.png",  # 标准格式
                    f"{img_base}.png",  # 简单格式
                ]

                for mask_name in possible_mask_names:
                    mask_path = os.path.join(self.target_dir, mask_name)
                    if os.path.exists(mask_path):
                        has_mask = True
                        break

            # 如果标签文件存在，加入有效列表
            if os.path.exists(label_file):
                if not self.target_dir or has_mask:
                    valid_images.append(img_file)
                    if len(valid_images) <= 5:  # 只打印前5个用于调试
                        logger.info(f"有效图像: {img_file}")

        self.image_files = valid_images
        logger.info(f"找到 {len(self.image_files)} 张有效图像用于训练")

        # 如果没有有效图像，发出警告
        if len(self.image_files) == 0:
            logger.warning(f"警告：没有找到有效的图像和掩码对！请检查目录结构和文件命名")
            logger.warning(f"图像目录: {image_dir}")
            logger.warning(f"标签目录: {label_dir}")
            logger.warning(f"掩码目录: {target_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 加载图像
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 应用数据转换
        if self.transform:
            image = self.transform(image)
        else:
            # 如果没有转换，手动将图像转换为PyTorch张量格式 [C, H, W]
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float() / 255.0

        # 获取对应的标签文件
        label_file = os.path.splitext(self.image_files[idx])[0] + '.json'
        label_path = os.path.join(self.label_dir, label_file)

        # 加载标签数据
        with open(label_path, 'r') as f:
            label_data = json.load(f)

        # 处理标签数据，提取点、框或掩码
        masks = []
        points = []
        boxes = []

        # 从标签中提取掩码以及潜在的提示点
        for annotation in label_data.get("annotations", []):
            if "segmentation" in annotation:
                # 从COCO RLE格式解码掩码
                mask = mask_utils.decode(annotation["segmentation"])
                masks.append(mask)

                # 使用边界框作为提示
                if "bbox" in annotation:
                    bbox = annotation["bbox"]  # [x, y, width, height]
                    # 转换为XYXY格式
                    box = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
                    boxes.append(box)

                # 可以使用掩码重心或边界框中心作为提示点
                if self.prompt_type == "point":
                    if "point_coords" in annotation:
                        # 直接使用标签中提供的点
                        point = annotation["point_coords"][0]  # [[x, y]]
                        points.append(point)
                    else:
                        # 使用边界框的中心作为提示点
                        if "bbox" in annotation:
                            bbox = annotation["bbox"]  # [x, y, width, height]
                            center_x = bbox[0] + bbox[2] / 2
                            center_y = bbox[1] + bbox[3] / 2
                            points.append([center_x, center_y])

        # 加载额外的目标掩码（如果存在）
        target_masks = []
        if self.target_dir:
            # 尝试多种掩码文件命名格式
            image_base = os.path.splitext(self.image_files[idx])[0]
            possible_mask_names = [
                f"{image_base}_target.png",  # 标准格式
                f"{image_base}.png",  # 简单格式
            ]

            for mask_name in possible_mask_names:
                target_path = os.path.join(self.target_dir, mask_name)
                if os.path.exists(target_path):
                    # 加载目标掩码
                    target_mask = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)
                    if target_mask is not None:
                        # 检查掩码值范围
                        max_val = target_mask.max()
                        min_val = target_mask.min()

                        # 二值化掩码（确保值为0或1用于损失计算）
                        threshold = 127 if max_val > 1 else 0.5
                        _, target_mask = cv2.threshold(target_mask, threshold, 1, cv2.THRESH_BINARY)

                        # 确保掩码有前景像素
                        if target_mask.sum() > 0:
                            target_masks.append(target_mask)
                            break  # 找到有效掩码后就跳出循环

        # 合并掩码数据
        if target_masks:
            # 将target_masks添加到从标签解析的masks中
            masks.extend(target_masks)

        # 转换为numpy数组或张量
        masks = np.stack(masks) if masks else np.zeros((0, image.shape[1], image.shape[2]), dtype=np.uint8)

        # 调整掩码尺寸以匹配图像尺寸
        if masks.shape[0] > 0 and (masks.shape[1] != image.shape[1] or masks.shape[2] != image.shape[2]):
            resized_masks = []
            for i in range(masks.shape[0]):
                resized_mask = cv2.resize(masks[i], (image.shape[2], image.shape[1]),
                                          interpolation=cv2.INTER_NEAREST)
                resized_masks.append(resized_mask)
            masks = np.stack(resized_masks)

        # 转换为张量
        masks_tensor = torch.tensor(masks, dtype=torch.float32)

        # 如果没有提示点，从掩码中生成一个
        if self.prompt_type == "point" and len(points) == 0 and masks.shape[0] > 0:
            # 从第一个掩码中找一个前景点作为提示
            mask = masks[0]
            y_indices, x_indices = np.where(mask > 0)
            if len(y_indices) > 0:
                # 选择中心点或随机点
                center_idx = len(y_indices) // 2
                points = [[x_indices[center_idx], y_indices[center_idx]]]

        if self.prompt_type == "point":
            prompts = np.array(points) if points else np.zeros((0, 2))
            prompt_labels = np.ones(len(points))  # 假设所有点都是前景
        elif self.prompt_type == "box":
            prompts = np.array(boxes) if boxes else np.zeros((0, 4))
        else:  # mask
            # 使用某个预定义的掩码作为提示
            prompts = masks[0] if len(masks) > 0 else np.zeros((image.shape[1], image.shape[2]))

        return {
            "image": image,
            "masks": masks_tensor,
            "prompts": torch.tensor(prompts, dtype=torch.float32),
            "prompt_labels": torch.tensor(prompt_labels, dtype=torch.long) if self.prompt_type == "point" else None,
            "image_path": img_path
        }


def finetune_sam(model_type, checkpoint_path, train_loader, val_loader=None,
                 prompt_type="point", epochs=10, learning_rate=1e-5,
                 save_dir="checkpoints", device="cuda"):
    """
    微调SAM模型

    Args:
        model_type (str): 模型类型 ("vit_h", "vit_l", "vit_b")
        checkpoint_path (str): 预训练模型路径
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        prompt_type (str): 提示类型 ("point", "box", "mask")
        epochs (int): 训练轮数
        learning_rate (float): 学习率
        save_dir (str): 模型保存目录
        device (str): 训练设备
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 检查预训练模型文件是否存在
    if not os.path.exists(checkpoint_path):
        error_msg = f"预训练模型文件 {checkpoint_path} 不存在!"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    logger.info(f"加载预训练模型 {model_type} 从 {checkpoint_path}")
    try:
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device)
    except Exception as e:
        logger.error(f"加载预训练模型时发生错误: {str(e)}")
        raise

    # 设置训练模式
    sam.train()

    # 创建优化器和学习率调度器
    optimizer = optim.AdamW(sam.parameters(), lr=learning_rate, weight_decay=0.01)

    # 使用余弦退火学习率调度，效果通常更好
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=learning_rate / 100
    )

    # 损失函数
    dice_loss = DiceLoss()
    focal_loss = FocalLoss()

    # 训练循环
    best_loss = float('inf')
    patience = 5  # 早停容忍度
    patience_counter = 0

    for epoch in range(epochs):
        logger.info(f"===== Epoch {epoch + 1}/{epochs} =====")
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"当前学习率: {current_lr:.8f}")

        # 训练阶段
        sam.train()
        train_loss = 0.0
        batch_count = 0
        skipped_batches = 0

        # 检查数据加载器是否为空
        if len(train_loader) == 0:
            logger.error(f"训练数据加载器为空！请检查数据集")
            return sam

        logger.info(f"训练数据加载器长度: {len(train_loader)}")

        for step, batch in enumerate(train_loader):
            # 检查批次是否为空
            if not batch:
                skipped_batches += 1
                continue

            # 从批次中获取数据
            images = batch["image"].to(device)
            gt_masks = batch["masks"].to(device)

            # 检查批次中是否有掩码
            if gt_masks.shape[1] == 0:  # 检查掩码维度是否为0
                skipped_batches += 1
                continue

            # 打印批次信息
            if step % 20 == 0:
                logger.info(f"批次 {step} - 图像形状: {images.shape}, 掩码形状: {gt_masks.shape}")
                if isinstance(batch["prompts"], list):
                    prompt_shapes = [p.shape for p in batch["prompts"]]
                    logger.info(f"提示点形状: {prompt_shapes}")
                else:
                    logger.info(f"提示点形状: {batch['prompts'].shape}")

            # 前向传播和损失计算
            total_loss = torch.tensor(0.0, device=device, requires_grad=True)
            valid_samples = 0

            if prompt_type == "point":
                # 处理点提示
                point_coords = batch["prompts"].to(device) if not isinstance(batch["prompts"], list) else None
                # point_labels = batch["prompt_labels"].to(device) if batch["prompt_labels"] is not None else None
                if isinstance(batch["prompt_labels"], list):
                    point_labels = batch["prompt_labels"]  # 保持列表形式
                else:
                    point_labels = batch["prompt_labels"].to(device) if batch["prompt_labels"] is not None else None

                # 批量处理所有样本
                for i in range(len(images)):
                    # 获取当前样本的点提示
                    if isinstance(batch["prompts"], list):
                        coords = batch["prompts"][i].to(device)
                        labels = batch["prompt_labels"][i].to(device) if batch["prompt_labels"] is not None else None
                    else:
                        coords = point_coords[i]
                        labels = point_labels[i] if point_labels is not None else None

                    # 修改：确保每个样本至少有一个提示点，即使是生成的
                    if coords.shape[0] == 0:
                        # 创建一个应急提示点（图像中心）
                        coords = torch.tensor([[images.shape[2] / 2, images.shape[3] / 2]], dtype=torch.float32,
                                              device=device)
                        labels = torch.ones(1, dtype=torch.long, device=device)

                        if step % 20 == 0 and i == 0:
                            logger.info(f"为样本 {i} 创建了应急提示点: {coords}")

                    # 跳过没有掩码的样本，但前面已经确保了有提示点
                    if gt_masks[i].shape[0] == 0:
                        continue

                    # 准备输入
                    try:
                        # 准备输入
                        # image_tensor 已经是 [1, 3, 1024, 1024]，不需要再次unsqueeze
                        image_tensor = images[i]  # 移除unsqueeze(0)

                        # 获取原始图像大小
                        original_size = (image_tensor.shape[1], image_tensor.shape[2])

                        # 使用混合精度加速训练
                        with torch.cuda.amp.autocast() if device == "cuda" else torch.amp.autocast(device_type=device):
                            # 先获取图像编码
                            image_embeddings = sam.image_encoder(image_tensor.unsqueeze(0))

                            # 调用prompt_encoder
                            sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                                points=(coords.unsqueeze(0),
                                        labels.unsqueeze(0) if labels is not None else torch.ones(1, coords.shape[0],
                                                                                                  device=device)),
                                boxes=None,
                                masks=None
                            )

                            # 调用mask_decoder
                            pred_masks, _ = sam.mask_decoder(
                                image_embeddings=image_embeddings,
                                image_pe=sam.prompt_encoder.get_dense_pe(),
                                sparse_prompt_embeddings=sparse_embeddings,
                                dense_prompt_embeddings=dense_embeddings,
                                multimask_output=False
                            )

                            # 后处理掩码
                            pred_masks = sam.postprocess_masks(
                                pred_masks,
                                input_size=(1024, 1024),
                                original_size=original_size
                            )

                            # 检查预测掩码的形状
                            if pred_masks.dim() == 3:  # [B, H, W]
                                # 添加通道维度
                                pred_masks = pred_masks.unsqueeze(1)  # [B, 1, H, W]

                            # 计算损失
                            sample_loss = 0.0
                            valid_gt_masks = 0
                            for j in range(gt_masks[i].shape[0]):
                                if gt_masks[i, j].sum() > 0:  # 确保真实掩码非空
                                    gt_mask = gt_masks[i, j]

                                    # 确保维度匹配
                                    if gt_mask.dim() == 2:  # [H, W]
                                        gt_mask = gt_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                                    elif gt_mask.dim() == 3:  # [1, H, W] or [C, H, W]
                                        gt_mask = gt_mask.unsqueeze(0)  # [1, C, H, W]

                                    # 计算损失
                                    d_loss = dice_loss(pred_masks, gt_mask)
                                    f_loss = focal_loss(pred_masks, gt_mask)
                                    mask_loss = d_loss + 0.5 * f_loss
                                    sample_loss += mask_loss
                                    valid_gt_masks += 1

                            # 只要至少有一个有效掩码
                            if valid_gt_masks > 0:
                                sample_loss = sample_loss / valid_gt_masks
                                total_loss = total_loss + sample_loss
                                valid_samples += 1

                                if step % 20 == 0 and i == 0:
                                    logger.info(
                                        f"样本 {i} 有效掩码数: {valid_gt_masks}, 损失: {sample_loss.item():.4f}")
                    except Exception as e:
                        logger.error(f"处理批次 {step} 样本 {i} 时出错: {str(e)}")
                        continue

            # 如果批次中至少有一个有效样本
            if valid_samples > 0:
                loss = total_loss / valid_samples

                # 反向传播和优化
                optimizer.zero_grad()
                loss.backward()

                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(sam.parameters(), max_norm=1.0)

                optimizer.step()

                train_loss += loss.item()
                batch_count += 1

                # 每10步打印一次损失
                if (step + 1) % 10 == 0:
                    logger.info(
                        f"Epoch [{epoch + 1}/{epochs}], Step [{step + 1}/{len(train_loader)}], Loss: {loss.item():.4f}, 有效样本: {valid_samples}")

        logger.info(f"跳过的批次: {skipped_batches}/{len(train_loader)}")

        # 计算平均训练损失
        if batch_count > 0:
            avg_train_loss = train_loss / batch_count
            logger.info(f"Epoch [{epoch + 1}/{epochs}], 平均训练损失: {avg_train_loss:.4f}")
        else:
            logger.warning(f"Epoch {epoch + 1} 中没有有效批次，无法计算平均损失")
            avg_train_loss = float('inf')

        # 验证阶段
        if val_loader is not None:
            sam.eval()
            val_loss = 0.0
            val_batch_count = 0
            val_skipped_batches = 0

            with torch.no_grad():
                for step, batch in enumerate(val_loader):
                    # 检查批次是否为空
                    if not batch:
                        val_skipped_batches += 1
                        continue

                    # 从批次中获取数据
                    images = batch["image"].to(device)
                    gt_masks = batch["masks"].to(device)

                    # 检查批次中是否有掩码
                    if gt_masks.shape[1] == 0:
                        val_skipped_batches += 1
                        continue

                    # 验证阶段损失计算
                    total_loss = torch.tensor(0.0, device=device)
                    valid_samples = 0

                    if prompt_type == "point":
                        # 处理点提示，类似训练阶段
                        point_coords = batch["prompts"].to(device) if not isinstance(batch["prompts"],
                                                                                     list) else None
                        # point_labels = batch["prompt_labels"].to(device) if batch[
                        #                                                         "prompt_labels"] is not None else None

                        # 改为:
                        if batch["prompt_labels"] is not None:
                            if isinstance(batch["prompt_labels"], list):
                                point_labels = batch["prompt_labels"]  # 保持列表形式
                            else:
                                point_labels = batch["prompt_labels"].to(device)  # 移动张量到设备
                        else:
                            point_labels = None

                        # 批量处理所有样本
                        for i in range(len(images)):
                            # 获取当前样本的点提示
                            if isinstance(batch["prompts"], list):
                                coords = batch["prompts"][i].to(device)
                                labels = batch["prompt_labels"][i].to(device) if batch[
                                                                                     "prompt_labels"] is not None else None
                            else:
                                coords = point_coords[i]
                                labels = point_labels[i] if point_labels is not None else None

                            # 确保每个样本至少有一个提示点
                            if coords.shape[0] == 0:
                                # 创建一个应急提示点（图像中心）
                                coords = torch.tensor([[images.shape[2] / 2, images.shape[3] / 2]],
                                                      dtype=torch.float32, device=device)
                                labels = torch.ones(1, dtype=torch.long, device=device)

                            # 跳过没有掩码的样本
                            if gt_masks[i].shape[0] == 0:
                                continue

                            # 准备输入
                            try:
                                # 准备输入
                                image_tensor = images[i]  # 移除unsqueeze(0)

                                # 获取原始图像大小
                                original_size = (image_tensor.shape[1], image_tensor.shape[2])

                                # 使用混合精度加速
                                with torch.cuda.amp.autocast() if device == "cuda" else torch.amp.autocast(
                                        device_type=device):
                                    # 先获取图像编码
                                    image_embeddings = sam.image_encoder(image_tensor.unsqueeze(0))

                                    # 调用prompt_encoder
                                    sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                                        points=(coords.unsqueeze(0),
                                                labels.unsqueeze(0) if labels is not None else torch.ones(1,
                                                                                                          coords.shape[
                                                                                                              0],
                                                                                                          device=device)),
                                        boxes=None,
                                        masks=None
                                    )

                                    # 调用mask_decoder
                                    pred_masks, _ = sam.mask_decoder(
                                        image_embeddings=image_embeddings,
                                        image_pe=sam.prompt_encoder.get_dense_pe(),
                                        sparse_prompt_embeddings=sparse_embeddings,
                                        dense_prompt_embeddings=dense_embeddings,
                                        multimask_output=False
                                    )

                                    # 后处理掩码
                                    pred_masks = sam.postprocess_masks(
                                        pred_masks,
                                        input_size=(1024, 1024),
                                        original_size=original_size
                                    )

                                    # 检查预测掩码的形状
                                    if pred_masks.dim() == 3:  # [B, H, W]
                                        # 添加通道维度
                                        pred_masks = pred_masks.unsqueeze(1)  # [B, 1, H, W]

                                    # 计算损失
                                    sample_loss = 0.0
                                    valid_gt_masks = 0
                                    for j in range(gt_masks[i].shape[0]):
                                        if gt_masks[i, j].sum() > 0:  # 确保真实掩码非空
                                            gt_mask = gt_masks[i, j]

                                            # 确保维度匹配
                                            if gt_mask.dim() == 2:  # [H, W]
                                                gt_mask = gt_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                                            elif gt_mask.dim() == 3:  # [1, H, W] or [C, H, W]
                                                gt_mask = gt_mask.unsqueeze(0)  # [1, C, H, W]

                                            # 计算损失
                                            d_loss = dice_loss(pred_masks, gt_mask)
                                            f_loss = focal_loss(pred_masks, gt_mask)
                                            mask_loss = d_loss + 0.5 * f_loss
                                            sample_loss += mask_loss
                                            valid_gt_masks += 1

                                    # 只要至少有一个有效掩码
                                    if valid_gt_masks > 0:
                                        sample_loss = sample_loss / valid_gt_masks
                                        total_loss = total_loss + sample_loss
                                        valid_samples += 1

                            except Exception as e:
                                logger.error(f"验证：处理批次 {step} 样本 {i} 时出错: {str(e)}")
                                continue

                    # 如果批次中至少有一个有效样本
                    if valid_samples > 0:
                        loss = total_loss / valid_samples
                        val_loss += loss.item()
                        val_batch_count += 1

                # 计算平均验证损失
                if val_batch_count > 0:
                    avg_val_loss = val_loss / val_batch_count
                    logger.info(f"验证：跳过的批次: {val_skipped_batches}/{len(val_loader)}")
                    logger.info(f"Epoch [{epoch + 1}/{epochs}], 平均验证损失: {avg_val_loss:.4f}")

                    # 更新学习率
                    scheduler.step()

                    # 保存最佳模型和早停
                    if avg_val_loss < best_loss:
                        best_loss = avg_val_loss
                        patience_counter = 0

                        # 保存最佳模型
                        checkpoint = {
                            "epoch": epoch + 1,
                            "model_state_dict": sam.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "loss": best_loss,
                        }
                        torch.save(checkpoint, os.path.join(save_dir, f"sam_{model_type}_best.pth"))
                        logger.info(f"保存最佳模型，损失: {best_loss:.4f}")
                    else:
                        patience_counter += 1
                        logger.info(f"验证损失未改善，耐心计数: {patience_counter}/{patience}")

                        if patience_counter >= patience:
                            logger.info(f"早停！{patience} 个epoch内验证损失未改善")
                            break
                else:
                    logger.warning(f"验证阶段没有有效批次，跳过学习率调整和模型保存")
                    # 即使验证没有有效批次，也要更新学习率
                    scheduler.step()
        else:
            # 如果没有验证数据，根据训练损失调度学习率
            scheduler.step()

        # 每个epoch保存一次检查点
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": sam.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_train_loss,
        }
        torch.save(checkpoint, os.path.join(save_dir, f"sam_{model_type}_epoch_{epoch + 1}.pth"))

    logger.info("训练完成！")
    return sam


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        # 确保输入和目标形状匹配
        if inputs.dim() == 4 and targets.dim() == 3:
            # 如果targets是3D而inputs是4D，添加一个维度
            targets = targets.unsqueeze(1)

        # 打印形状以进行调试
        if inputs.shape != targets.shape:
            logger.warning(f"DiceLoss形状不匹配: inputs {inputs.shape}, targets {targets.shape}")
            # 尝试调整目标形状
            targets = targets.reshape(inputs.shape)

        # 确保输入是合适的形状
        if inputs.dim() > 2:
            inputs = inputs.view(inputs.size(0), -1)  # N,H,W => N,H*W
        else:
            inputs = inputs.view(-1)

        if targets.dim() > 2:
            targets = targets.view(targets.size(0), -1)
        else:
            targets = targets.view(-1)

        # 检查输入是否为空
        if inputs.numel() == 0 or targets.numel() == 0:
            # 返回一个零张量，但保持梯度图连接
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)

        # 应用Sigmoid激活函数确保输入在[0,1]范围内
        inputs = torch.sigmoid(inputs)

        # 计算交集
        intersection = (inputs * targets).sum()
        total = (inputs.sum() + targets.sum())

        # 如果总和太小，很可能是空掩码
        if total < smooth:
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)

        # 计算Dice系数
        dice = (2. * intersection + smooth) / (total + smooth)

        # 记录调试信息
        if torch.isnan(dice).any() or torch.isinf(dice).any():
            logger.warning(f"警告: Dice得分计算异常 - intersection: {intersection.item()}, total: {total.item()}")
            # 返回一个安全值
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)

        return 1 - dice


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        # 检查输入是否为空
        if inputs.numel() == 0 or targets.numel() == 0:
            # 返回一个零张量，但保持梯度图连接
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)

        try:
            # 确保输入和目标形状匹配
            if inputs.dim() == 4 and targets.dim() == 3:
                # 如果targets是3D而inputs是4D，添加一个维度
                targets = targets.unsqueeze(1)

            # 打印形状以进行调试
            if inputs.shape != targets.shape:
                logger.warning(f"形状不匹配: inputs {inputs.shape}, targets {targets.shape}")
                # 尝试调整目标形状
                targets = targets.reshape(inputs.shape)

            # 使用带有logits的二元交叉熵
            BCE = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            pt = torch.exp(-BCE)
            F_loss = self.alpha * (1 - pt) ** self.gamma * BCE

            # 检查损失是否有效
            if torch.isnan(F_loss.mean()).any() or torch.isinf(F_loss.mean()).any():
                logger.warning(f"警告: Focal Loss计算异常，返回零损失")
                return torch.tensor(0.0, device=inputs.device, requires_grad=True)

            return F_loss.mean()
        except Exception as e:
            logger.error(f"Focal Loss计算出错: {str(e)}")
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)


def transform_fn(image):
    # 确保图像是numpy数组
    if isinstance(image, np.ndarray):
        # 转换为PIL Image
        image = Image.fromarray(image)

    # 应用PyTorch的转换
    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return transform(image)


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="微调SAM模型")
    parser.add_argument("--model_type", type=str, default="vit_b", choices=["vit_b", "vit_l", "vit_h"], help="模型类型")
    parser.add_argument("--checkpoint_path", type=str, default="sam_vit_b_01ec64.pth", help="预训练模型路径")
    parser.add_argument("--train_dir", type=str, default="filtered_dataset/train", help="训练数据目录")
    parser.add_argument("--test_dir", type=str, default="filtered_dataset/test", help="测试数据目录")
    parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="学习率")
    parser.add_argument("--prompt_type", type=str, default="point", choices=["point", "box", "mask"], help="提示类型")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="模型保存目录")
    parser.add_argument("--log_dir", type=str, default="logs", help="日志保存目录")
    args = parser.parse_args()

    # 更新日志目录
    global log_dir
    log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)

    # 更新日志文件路径
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.close()
            logger.removeHandler(handler)

    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"sam_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # 配置
    model_type = args.model_type
    checkpoint_path = args.checkpoint_path
    train_dir = args.train_dir
    test_dir = args.test_dir
    batch_size = args.batch_size
    epochs = args.epochs
    learning_rate = args.learning_rate
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompt_type = args.prompt_type
    save_dir = args.save_dir

    logger.info(f"设备: {device}")
    logger.info(f"模型类型: {model_type}")
    logger.info(f"提示类型: {prompt_type}")
    logger.info(f"训练目录: {train_dir}")
    logger.info(f"测试目录: {test_dir}")
    logger.info(f"日志保存目录: {log_dir}")
    logger.info(f"模型保存目录: {save_dir}")

    # 查找图像、标签和掩码的子目录路径
    def find_subdirs(root_dir):
        # 确保根目录存在
        if not os.path.exists(root_dir):
            logger.error(f"目录不存在: {root_dir}")
            raise FileNotFoundError(f"目录不存在: {root_dir}")

        # 列出所有子目录
        subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        logger.info(f"在{root_dir}中找到子目录: {subdirs}")

        # 查找图像、标签和掩码目录
        img_dir = None
        label_dir = None
        target_dir = None

        # 优先查找指定名称的目录
        if "images" in subdirs:
            img_dir = os.path.join(root_dir, "images")

        if "labels" in subdirs:
            label_dir = os.path.join(root_dir, "labels")

        # 查找各种可能的掩码目录名
        mask_dir_names = ["targets", "masks", "train_targets", "test_targets"]
        for name in mask_dir_names:
            if name in subdirs:
                target_dir = os.path.join(root_dir, name)
                break

        # 如果使用标准名称没找到，查找可能包含"mask"或"target"的目录
        if target_dir is None:
            for subdir in subdirs:
                if "mask" in subdir.lower() or "target" in subdir.lower():
                    target_dir = os.path.join(root_dir, subdir)
                    break

        # 返回找到的目录
        return img_dir, label_dir, target_dir

    # 查找训练和测试数据目录
    train_img_dir, train_label_dir, train_target_dir = find_subdirs(train_dir)
    test_img_dir, test_label_dir, test_target_dir = find_subdirs(test_dir)

    logger.info(f"训练图像目录: {train_img_dir}")
    logger.info(f"训练标签目录: {train_label_dir}")
    logger.info(f"训练掩码目录: {train_target_dir}")
    logger.info(f"测试图像目录: {test_img_dir}")
    logger.info(f"测试标签目录: {test_label_dir}")
    logger.info(f"测试掩码目录: {test_target_dir}")

    # 创建数据集
    train_dataset = SAMDataset(
        image_dir=train_img_dir,
        label_dir=train_label_dir,
        target_dir=train_target_dir,
        transform=transform_fn,  # 使用transform_fn函数
        prompt_type=prompt_type
    )

    test_dataset = SAMDataset(
        image_dir=test_img_dir if test_img_dir else os.path.join(test_dir, "images"),
        label_dir=test_label_dir if test_label_dir else os.path.join(test_dir, "labels"),
        target_dir=test_target_dir if test_target_dir else os.path.join(test_dir, "targets"),
        transform=transform_fn,
        prompt_type=prompt_type
    )

    # 打印数据集大小
    logger.info(f"训练数据集大小: {len(train_dataset)}")
    logger.info(f"测试数据集大小: {len(test_dataset)}")

    # 如果数据集为空，提前退出
    if len(train_dataset) == 0:
        logger.error("训练数据集为空，无法继续")
        return

    # 创建数据加载器（使用自定义的collate_fn）
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=sam_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=sam_collate_fn
    )

    # 微调模型
    sam = finetune_sam(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        train_loader=train_loader,
        val_loader=test_loader,
        prompt_type=prompt_type,
        epochs=epochs,
        learning_rate=learning_rate,
        save_dir=save_dir,
        device=device
    )

    # 保存最终模型
    os.makedirs(save_dir, exist_ok=True)
    torch.save(sam.state_dict(), os.path.join(save_dir, f"sam_{model_type}_final.pth"))
    logger.info(f"已保存最终模型到 {os.path.join(save_dir, f'sam_{model_type}_final.pth')}")


if __name__ == "__main__":
    main()