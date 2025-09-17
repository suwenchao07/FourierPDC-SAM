import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry
import logging
from datetime import datetime
import argparse
from tqdm import tqdm
import json
from thop import profile  # 用于计算FLOPs
import matplotlib.cm as cm
 # 另一种计算FLOPs的方法
from torchvision import transforms

# 从您的训练脚本导入相关类和函数
from train_sam_model import SAMDataset, sam_collate_fn, transform_fn

# 创建日志文件夹
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, f"sam_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger()


def calculate_iou(pred_mask, gt_mask):
    """计算交并比 (IoU)"""
    # 确保掩码是二值的
    pred_mask = (pred_mask > 0.5).float()
    gt_mask = (gt_mask > 0.5).float()

    # 计算交集和并集
    intersection = (pred_mask * gt_mask).sum()
    union = pred_mask.sum() + gt_mask.sum() - intersection

    # 防止除以零
    if union < 1e-6:
        return 0.0

    iou = intersection / union
    return iou.item()


def calculate_dice(pred_mask, gt_mask):
    """计算Dice系数"""
    # 确保掩码是二值的
    pred_mask = (pred_mask > 0.5).float()
    gt_mask = (gt_mask > 0.5).float()

    # 计算交集
    intersection = (pred_mask * gt_mask).sum()

    # 计算总和
    total = pred_mask.sum() + gt_mask.sum()

    # 防止除以零
    if total < 1e-6:
        return 0.0

    dice = (2.0 * intersection) / total
    return dice.item()


def calculate_precision_recall_f1(pred_mask, gt_mask):
    """计算精确率、召回率和F1分数"""
    # 确保掩码是二值的
    pred_mask = (pred_mask > 0.5).float()
    gt_mask = (gt_mask > 0.5).float()

    # 计算真阳性、假阳性和假阴性
    true_positive = (pred_mask * gt_mask).sum()
    false_positive = pred_mask.sum() - true_positive
    false_negative = gt_mask.sum() - true_positive

    # 计算精确率
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0

    # 计算召回率
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0

    # 计算F1分数
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision.item(), recall.item(), f1.item()


def calculate_boundary_f1(pred_mask, gt_mask, boundary_width=2):
    """计算边界F1分数"""
    # 确保掩码是numpy数组
    pred_mask = pred_mask.detach().cpu().numpy()
    gt_mask = gt_mask.detach().cpu().numpy()

    # 二值化掩码
    pred_mask = (pred_mask > 0.5).astype(np.uint8)
    gt_mask = (gt_mask > 0.5).astype(np.uint8)

    # 使用形态学操作找到边界
    kernel = np.ones((3, 3), np.uint8)
    pred_dilate = cv2.dilate(pred_mask, kernel, iterations=boundary_width)
    pred_erode = cv2.erode(pred_mask, kernel, iterations=boundary_width)
    pred_boundary = pred_dilate - pred_erode

    gt_dilate = cv2.dilate(gt_mask, kernel, iterations=boundary_width)
    gt_erode = cv2.erode(gt_mask, kernel, iterations=boundary_width)
    gt_boundary = gt_dilate - gt_erode

    # 计算边界的精确率和召回率
    true_positive = np.sum(pred_boundary * gt_boundary)
    false_positive = np.sum(pred_boundary) - true_positive
    false_negative = np.sum(gt_boundary) - true_positive

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0

    # 计算F1分数
    boundary_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return boundary_f1


def generate_heatmap(model, image_tensor, coords, labels, device="cuda", save_path=None):
    """
    生成模型关注区域的热力图

    Args:
        model: SAM模型
        image_tensor: 输入图像张量
        coords: 提示点坐标
        labels: 提示点标签
        device: 设备
        save_path: 保存路径

    Returns:
        heatmap: 热力图
        overlaid_image: 叠加图像
    """
    # 确保图像张量形状正确
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)  # [1, C, H, W]

    # 获取原始图像大小
    original_size = (image_tensor.shape[2], image_tensor.shape[3])

    with torch.no_grad():
        # 获取图像特征
        image_embeddings = model.image_encoder(image_tensor)

        # 调用prompt_encoder
        sparse_embeddings, dense_embeddings = model.prompt_encoder(
            points=(coords.unsqueeze(0),
                    labels.unsqueeze(0) if labels is not None else torch.ones(1, coords.shape[0], device=device)),
            boxes=None,
            masks=None
        )

        # 由于无法直接访问注意力权重，我们使用特征图的方差来近似关注区域
        # 这种方法基于这样的假设：模型关注区域的特征应有更高的变化
        feature_map = torch.mean(dense_embeddings, dim=1).squeeze().detach().cpu().numpy()

        # 按空间维度归一化特征图
        feature_variance = np.var(feature_map, axis=0)

        # 将方差图调整到图像大小
        attention_map = cv2.resize(feature_variance, (original_size[1], original_size[0]))

        # 标准化为0-1范围
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)

        # 获取掩码预测来辅助可视化
        pred_masks, _ = model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False
        )

        # 后处理掩码
        pred_masks = model.postprocess_masks(
            pred_masks,
            input_size=(1024, 1024),
            original_size=original_size
        ).squeeze()

        # 将预测掩码转换为numpy数组
        mask_np = pred_masks.cpu().numpy()
        mask_np = (mask_np > 0.5).astype(np.float32)

        # 使用掩码边缘增强热力图
        edges = cv2.Canny(np.uint8(mask_np * 255), 100, 200)
        edges = edges.astype(np.float32) / 255.0

        # 融合掩码边缘和特征方差
        attention_map = 0.7 * attention_map + 0.3 * edges
        attention_map = np.clip(attention_map, 0, 1)

        # 将注意力图转换为热力图
        heatmap = cm.jet(attention_map)[:, :, :3]  # 排除alpha通道

        # 将图像张量转换为numpy数组
        image_np = image_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)

        # 反标准化图像以显示
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = ((image_np * std + mean) * 255).astype(np.uint8)

        # 创建热力图叠加图像
        overlaid_image = image_np.copy()
        for c in range(3):
            overlaid_image[:, :, c] = np.clip(image_np[:, :, c] * (1 - 0.5) + (heatmap[:, :, c] * 255) * 0.5, 0, 255)

        # 绘制提示点
        pts_image = overlaid_image.copy()
        for i in range(coords.shape[0]):
            x, y = int(coords[i, 0].item()), int(coords[i, 1].item())
            color = (0, 0, 255) if labels is None or labels[i].item() == 1 else (255, 0, 0)
            cv2.circle(pts_image, (x, y), 5, color, -1)

        if save_path:
            plt.figure(figsize=(15, 5))

            plt.subplot(1, 3, 1)
            plt.imshow(image_np)
            # 绘制提示点
            for i in range(coords.shape[0]):
                x, y = coords[i, 0].item(), coords[i, 1].item()
                color = 'red' if labels is None or labels[i].item() == 1 else 'blue'
                plt.scatter(x, y, c=color, s=40, marker='o')
            plt.title("Input Image with Prompts")
            plt.axis("off")

            plt.subplot(1, 3, 2)
            plt.imshow(heatmap)
            plt.title("Feature Activation Map")
            plt.axis("off")

            plt.subplot(1, 3, 3)
            plt.imshow(pts_image.astype(np.uint8))
            plt.imshow(mask_np, alpha=0.3, cmap='cool')
            plt.title("Prediction with Heatmap")
            plt.axis("off")

            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()

        return heatmap, overlaid_image


def count_parameters(model):
    """
    计算模型参数量

    Args:
        model: 模型

    Returns:
        total_params: 总参数量
        trainable_params: 可训练参数量
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"总参数量: {total_params:,} ({total_params / 1e6:.2f}M)")
    logger.info(f"可训练参数量: {trainable_params:,} ({trainable_params / 1e6:.2f}M)")

    # 分模块打印参数量
    logger.info("\n各模块参数量:")
    for name, module in model.named_children():
        module_params = sum(p.numel() for p in module.parameters())
        logger.info(f"  {name}: {module_params:,} ({module_params / 1e6:.2f}M)")

    return total_params, trainable_params


def calculate_flops(model, input_size=(3, 1024, 1024), device="cuda"):
    """
    计算模型的FLOPs

    Args:
        model: SAM模型
        input_size: 输入尺寸
        device: 设备

    Returns:
        gflops: GFLOPs
    """
    try:
        # 创建一个包装类来处理SAM模型的特殊输入需求
        class SAMWrapper(torch.nn.Module):
            def __init__(self, sam_model):
                super().__init__()
                self.sam_model = sam_model

            def forward(self, x):
                # 只计算图像编码器的FLOPs，因为这是SAM中计算量最大的部分
                return self.sam_model.image_encoder(x)

        # 创建包装模型
        wrapped_model = SAMWrapper(model)
        wrapped_model.to(device)

        # 创建示例输入
        input_tensor = torch.randn(1, *input_size).to(device)

        # 使用thop计算FLOPs
        macs, params = profile(wrapped_model, inputs=(input_tensor,))
        gflops = macs * 2 / 1e9  # MACs转换为FLOPs然后转换为GFLOPs

        logger.info(f"图像编码器GFLOPs: {gflops:.2f} GFLOPs")

        # 尝试分别计算SAM各组件的FLOPs
        logger.info("分别计算各组件的GFLOPs...")

        # 1. 图像编码器
        image_encoder_macs, _ = profile(model.image_encoder, inputs=(input_tensor,))
        image_encoder_gflops = image_encoder_macs * 2 / 1e9
        logger.info(f"    图像编码器: {image_encoder_gflops:.2f} GFLOPs")

        # 2. 提示编码器
        # 创建样例输入
        point_coords = torch.randint(0, 1024, (1, 5, 2)).float().to(device)  # 5个提示点
        point_labels = torch.randint(0, 2, (1, 5)).to(device)  # 5个标签

        prompt_encoder_macs, _ = profile(model.prompt_encoder,
                                         inputs=({"points": (point_coords, point_labels),
                                                  "boxes": None,
                                                  "masks": None},))
        prompt_encoder_gflops = prompt_encoder_macs * 2 / 1e9
        logger.info(f"    提示编码器: {prompt_encoder_gflops:.2f} GFLOPs")

        # 3. 掩码解码器
        # 使用之前组件的输出创建样例输入
        with torch.no_grad():
            image_embeddings = model.image_encoder(input_tensor)
            sparse_embeddings, dense_embeddings = model.prompt_encoder(
                points=(point_coords, point_labels),
                boxes=None,
                masks=None
            )

        mask_decoder_macs, _ = profile(model.mask_decoder,
                                       inputs=(image_embeddings,
                                               model.prompt_encoder.get_dense_pe(),
                                               sparse_embeddings,
                                               dense_embeddings,
                                               False))  # multimask_output=False
        mask_decoder_gflops = mask_decoder_macs * 2 / 1e9
        logger.info(f"    掩码解码器: {mask_decoder_gflops:.2f} GFLOPs")

        # 总GFLOPs
        total_gflops = image_encoder_gflops + prompt_encoder_gflops + mask_decoder_gflops
        logger.info(f"SAM总GFLOPs: {total_gflops:.2f} GFLOPs")

        return {
            "total_gflops": total_gflops,
            "image_encoder_gflops": image_encoder_gflops,
            "prompt_encoder_gflops": prompt_encoder_gflops,
            "mask_decoder_gflops": mask_decoder_gflops
        }
    except Exception as e:
        logger.error(f"计算FLOPs时出错: {str(e)}")
        # 备用方法：只计算图像编码器的FLOPs
        try:
            logger.info("尝试仅计算图像编码器的FLOPs...")
            macs, _ = profile(model.image_encoder, inputs=(input_tensor,))
            gflops = macs * 2 / 1e9
            logger.info(f"图像编码器GFLOPs: {gflops:.2f} GFLOPs")
            return {"image_encoder_gflops": gflops}
        except Exception as e2:
            logger.error(f"备用方法计算FLOPs时出错: {str(e2)}")
            return None


def evaluate_sam_model(model, test_loader, prompt_type="point", device="cuda", output_dir="results",
                       save_visualizations=True, num_visualizations=10, generate_heatmaps=True, num_heatmaps=5):
    """
    评估SAM模型性能

    Args:
        model: SAM模型
        test_loader: 测试数据加载器
        prompt_type: 提示类型
        device: 设备
        output_dir: 输出目录
        save_visualizations: 是否保存可视化结果
        num_visualizations: 要保存的可视化结果数量
        generate_heatmaps: 是否生成热力图
        num_heatmaps: 要生成的热力图数量

    Returns:
        metrics_dict: 包含评估指标的字典
    """
    # 打印模型参数量
    total_params, trainable_params = count_parameters(model)

    # 尝试计算模型FLOPs
    try:
        gflops = calculate_flops(model, device=device)
    except:
        logger.warning("无法计算模型FLOPs，跳过")

    # 创建输出目录
    if save_visualizations:
        os.makedirs(output_dir, exist_ok=True)
        vis_dir = os.path.join(output_dir, "visualizations")
        os.makedirs(vis_dir, exist_ok=True)

    # 创建热力图目录
    if generate_heatmaps:
        heatmap_dir = os.path.join(output_dir, "heatmaps")
        os.makedirs(heatmap_dir, exist_ok=True)

    # 设置模型为评估模式
    model.eval()

    # 初始化指标列表
    ious = []
    dices = []
    precisions = []
    recalls = []
    f1_scores = []
    boundary_f1s = []

    # 遍历测试数据
    visualized_count = 0
    heatmap_count = 0

    for step, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
        # 检查批次是否为空
        if not batch:
            continue

        # 从批次中获取数据
        images = batch["image"].to(device)
        gt_masks = batch["masks"].to(device)

        # 检查批次中是否有掩码
        if gt_masks.shape[1] == 0:
            continue

        batch_iou = []
        batch_dice = []
        batch_precision = []
        batch_recall = []
        batch_f1 = []
        batch_boundary_f1 = []

        # 批量处理所有样本
        for i in range(len(images)):
            # 获取当前样本的点提示
            if isinstance(batch["prompts"], list):
                coords = batch["prompts"][i].to(device)
                labels = batch["prompt_labels"][i].to(device) if batch["prompt_labels"] is not None else None
            else:
                coords = batch["prompts"][i].to(device)
                labels = batch["prompt_labels"][i].to(device) if batch["prompt_labels"] is not None else None

            # 确保每个样本至少有一个提示点
            if coords.shape[0] == 0:
                # 创建一个应急提示点（图像中心）
                coords = torch.tensor([[images.shape[2] / 2, images.shape[3] / 2]], dtype=torch.float32, device=device)
                labels = torch.ones(1, dtype=torch.long, device=device)

            # 跳过没有掩码的样本
            if gt_masks[i].shape[0] == 0:
                continue

            # 准备输入
            try:
                # 准备输入
                image_tensor = images[i]

                # 获取原始图像大小
                original_size = (image_tensor.shape[1], image_tensor.shape[2])

                with torch.no_grad():
                    # 获取图像编码
                    image_embeddings = model.image_encoder(image_tensor.unsqueeze(0))

                    # 调用prompt_encoder
                    sparse_embeddings, dense_embeddings = model.prompt_encoder(
                        points=(coords.unsqueeze(0),
                                labels.unsqueeze(0) if labels is not None else torch.ones(1, coords.shape[0],
                                                                                          device=device)),
                        boxes=None,
                        masks=None
                    )

                    # 调用mask_decoder
                    pred_masks, _ = model.mask_decoder(
                        image_embeddings=image_embeddings,
                        image_pe=model.prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_embeddings,
                        dense_prompt_embeddings=dense_embeddings,
                        multimask_output=False
                    )

                    # 后处理掩码
                    pred_masks = model.postprocess_masks(
                        pred_masks,
                        input_size=(1024, 1024),
                        original_size=original_size
                    ).squeeze(0)  # [1, H, W]

                # 计算每个真实掩码的指标
                sample_iou = []
                sample_dice = []
                sample_precision = []
                sample_recall = []
                sample_f1 = []
                sample_boundary_f1 = []

                for j in range(gt_masks[i].shape[0]):
                    if gt_masks[i, j].sum() > 0:  # 确保真实掩码非空
                        gt_mask = gt_masks[i, j]

                        # 计算各项指标
                        iou_val = calculate_iou(pred_masks[0], gt_mask)
                        dice_val = calculate_dice(pred_masks[0], gt_mask)
                        precision_val, recall_val, f1_val = calculate_precision_recall_f1(pred_masks[0], gt_mask)
                        boundary_f1_val = calculate_boundary_f1(pred_masks[0], gt_mask)

                        sample_iou.append(iou_val)
                        sample_dice.append(dice_val)
                        sample_precision.append(precision_val)
                        sample_recall.append(recall_val)
                        sample_f1.append(f1_val)
                        sample_boundary_f1.append(boundary_f1_val)

                # 取每个样本的最佳指标
                if sample_iou:
                    batch_iou.append(max(sample_iou))
                    batch_dice.append(max(sample_dice))
                    best_idx = np.argmax(sample_iou)
                    batch_precision.append(sample_precision[best_idx])
                    batch_recall.append(sample_recall[best_idx])
                    batch_f1.append(sample_f1[best_idx])
                    batch_boundary_f1.append(sample_boundary_f1[best_idx])

                # 保存可视化结果
                if save_visualizations and visualized_count < num_visualizations:
                    # 将张量转换为numpy数组
                    original_image = image_tensor.cpu().numpy().transpose(1, 2, 0)
                    original_image = (original_image * 255).astype(np.uint8)

                    # 反标准化图像以显示
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    original_image = ((original_image / 255.0) * std + mean) * 255
                    original_image = original_image.astype(np.uint8)

                    # 获取预测掩码和真实掩码
                    pred_mask = pred_masks[0].cpu().numpy()
                    pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255

                    # 获取最佳匹配的真实掩码
                    if sample_iou:
                        best_gt_idx = np.argmax(sample_iou)
                        gt_mask = gt_masks[i, best_gt_idx].cpu().numpy()
                        gt_mask = (gt_mask > 0.5).astype(np.uint8) * 255

                        # 绘制结果
                        plt.figure(figsize=(15, 5))

                        plt.subplot(1, 3, 1)
                        plt.imshow(original_image)
                        plt.title('Original Image')
                        plt.axis('off')

                        plt.subplot(1, 3, 2)
                        plt.imshow(original_image)
                        plt.imshow(gt_mask, alpha=0.5, cmap='jet')
                        plt.scatter(coords[:, 0].cpu(), coords[:, 1].cpu(), c='red', s=20)
                        plt.title('Ground Truth')
                        plt.axis('off')

                        plt.subplot(1, 3, 3)
                        plt.imshow(original_image)
                        plt.imshow(pred_mask, alpha=0.5, cmap='jet')
                        plt.scatter(coords[:, 0].cpu(), coords[:, 1].cpu(), c='red', s=20)
                        plt.title(f'Prediction (IoU: {sample_iou[best_gt_idx]:.4f})')
                        plt.axis('off')

                        # 保存图像
                        fig_path = os.path.join(vis_dir, f'sample_{step}_{i}.png')
                        plt.savefig(fig_path, dpi=200, bbox_inches='tight')
                        plt.close()

                        visualized_count += 1

                # 生成热力图
                if generate_heatmaps and heatmap_count < num_heatmaps and sample_iou and max(sample_iou) > 0.7:
                    try:
                        heatmap_path = os.path.join(heatmap_dir, f'heatmap_{step}_{i}.png')
                        heatmap, _ = generate_heatmap(
                            model,
                            image_tensor.unsqueeze(0),
                            coords,
                            labels,
                            device,
                            save_path=heatmap_path
                        )
                        heatmap_count += 1
                    except Exception as e:
                        logger.error(f"生成热力图时出错: {str(e)}")

            except Exception as e:
                logger.error(f"处理批次 {step} 样本 {i} 时出错: {str(e)}")
                continue

        # 将批次指标添加到总体指标列表
        ious.extend(batch_iou)
        dices.extend(batch_dice)
        precisions.extend(batch_precision)
        recalls.extend(batch_recall)
        f1_scores.extend(batch_f1)
        boundary_f1s.extend(batch_boundary_f1)

        # 每10步打印一次当前评估进度
        if (step + 1) % 10 == 0:
            avg_iou = sum(ious) / len(ious) if ious else 0
            avg_dice = sum(dices) / len(dices) if dices else 0
            logger.info(f"Step [{step + 1}/{len(test_loader)}], Avg IoU: {avg_iou:.4f}, Avg Dice: {avg_dice:.4f}")

    # 计算平均指标
    avg_iou = sum(ious) / len(ious) if ious else 0
    avg_dice = sum(dices) / len(dices) if dices else 0
    avg_precision = sum(precisions) / len(precisions) if precisions else 0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    avg_boundary_f1 = sum(boundary_f1s) / len(boundary_f1s) if boundary_f1s else 0

    # 打印最终评估结果
    logger.info("========== 评估结果 ==========")
    logger.info(f"平均IoU: {avg_iou:.4f}")
    logger.info(f"平均Dice系数: {avg_dice:.4f}")
    logger.info(f"平均精确率: {avg_precision:.4f}")
    logger.info(f"平均召回率: {avg_recall:.4f}")
    logger.info(f"平均F1分数: {avg_f1:.4f}")
    logger.info(f"平均边界F1分数: {avg_boundary_f1:.4f}")
    logger.info(f"评估样本数: {len(ious)}")

    # 保存评估结果为JSON
    metrics_dict = {
        "iou": avg_iou,
        "dice": avg_dice,
        "precision": avg_precision,
        "recall": avg_recall,
        "f1": avg_f1,
        "boundary_f1": avg_boundary_f1,
        "num_samples": len(ious),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "gflops": gflops if 'gflops' in locals() else None
    }

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics_dict, f, indent=4)

    return metrics_dict


def predict_folder_images(model, folder_path, output_dir="predictions", prompt_type="center", device="cuda"):
    """
    对指定文件夹中的所有图片进行预测
    """
    # 导入必要的模块
    from torchvision import transforms

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取文件夹中的所有图片
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

    if not image_files:
        logger.warning(f"文件夹 {folder_path} 中没有找到图片")
        return

    logger.info(f"在文件夹 {folder_path} 中找到 {len(image_files)} 张图片")

    # 设置模型为评估模式
    model.eval()

    # 处理每张图片
    for img_name in tqdm(image_files, desc="Processing images"):
        img_path = os.path.join(folder_path, img_name)
        try:
            # 读取图片
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"无法读取图片: {img_path}")
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 创建图片预处理函数
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

            # 转换为PIL图像
            pil_img = Image.fromarray(img)
            img_tensor = transform(pil_img).to(device)

            # 获取图像嵌入
            with torch.no_grad():
                # 生成提示点
                h, w = img.shape[:2]
                if prompt_type == "center":
                    # 使用图像中心作为提示点
                    point_coords = np.array([[w // 2, h // 2]])
                elif prompt_type == "grid":
                    # 使用网格点作为提示点
                    grid_size = 3
                    x = np.linspace(w * 0.2, w * 0.8, grid_size)
                    y = np.linspace(h * 0.2, h * 0.8, grid_size)
                    points = []
                    for i in range(grid_size):
                        for j in range(grid_size):
                            points.append([int(x[j]), int(y[i])])
                    point_coords = np.array(points)
                elif prompt_type == "random":
                    # 使用随机点作为提示点
                    num_points = 5
                    point_coords = np.array([[np.random.randint(w * 0.2, w * 0.8),
                                              np.random.randint(h * 0.2, h * 0.8)]
                                             for _ in range(num_points)])
                else:
                    raise ValueError(f"未知的提示点类型: {prompt_type}")

                # 所有点都设为前景(1)
                point_labels = np.ones(len(point_coords))

                # 将坐标和标签转换为张量
                point_coords_tensor = torch.tensor(point_coords, dtype=torch.float32, device=device)
                point_labels_tensor = torch.tensor(point_labels, dtype=torch.long, device=device)

                # 获取图像嵌入
                image_embedding = model.image_encoder(img_tensor.unsqueeze(0))

                # 调用prompt_encoder
                sparse_embeddings, dense_embeddings = model.prompt_encoder(
                    points=(point_coords_tensor.unsqueeze(0),
                            point_labels_tensor.unsqueeze(0)),
                    boxes=None,
                    masks=None
                )

                # 调用mask_decoder
                mask_predictions, low_res_logits = model.mask_decoder(
                    image_embeddings=image_embedding,
                    image_pe=model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False  # 只输出一个掩码
                )

                # 后处理掩码
                masks = model.postprocess_masks(
                    mask_predictions,
                    input_size=(1024, 1024),
                    original_size=(h, w)
                )

                # 获取掩码
                mask = masks[0, 0].cpu().numpy()  # [0, 0] 表示第一个批次的第一个掩码
                mask = (mask > 0.5).astype(np.float32)

                # 获取热力图数据 - 改进的热力图生成
                # 获取热力图数据 - 改进的热力图生成
                if isinstance(low_res_logits, torch.Tensor):
                    # 1. 获取低分辨率logits
                    try:
                        # 打印logits的形状以帮助调试
                        logger.info(f"low_res_logits shape: {low_res_logits.shape}")

                        # 确保我们获取正确的logits元素，根据其维度
                        if len(low_res_logits.shape) == 4:  # [batch, channels, height, width]
                            logits = low_res_logits[0, 0].cpu().numpy()
                        elif len(low_res_logits.shape) == 3:  # [batch, height, width]
                            logits = low_res_logits[0].cpu().numpy()
                        else:
                            logger.warning(f"意外的logits形状: {low_res_logits.shape}，将使用掩码作为热力图")
                            logits = None

                        # 检查logits是否是一个有效的NumPy数组
                        if logits is not None:
                            logger.info(f"logits shape: {logits.shape}, type: {type(logits)}")

                            # 检查logits是否包含NaN或Inf
                            if np.isnan(logits).any() or np.isinf(logits).any():
                                logger.warning("logits包含NaN或Inf值，将使用掩码作为热力图")
                                logits = None

                        if logits is not None:
                            # 2. 应用sigmoid以获得概率
                            prob_map = 1 / (1 + np.exp(-logits))

                            # 检查prob_map是否是有效的NumPy数组
                            logger.info(f"prob_map shape: {prob_map.shape}, type: {type(prob_map)}")

                            # 打印prob_map的统计信息以帮助调试
                            logger.info(
                                f"prob_map min: {np.min(prob_map)}, max: {np.max(prob_map)}, mean: {np.mean(prob_map)}")

                            # 3. 放大到原始图像大小
                            heatmap_data = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)

                            # 应用一些基本的对比度增强
                            if np.max(heatmap_data) > np.min(heatmap_data):
                                # 归一化到0-1范围
                                heatmap_data = (heatmap_data - np.min(heatmap_data)) / (
                                            np.max(heatmap_data) - np.min(heatmap_data))

                        else:
                            # 回退到使用掩码
                            heatmap_data = mask
                    except Exception as e:
                        logger.error(f"处理logits时出错: {str(e)}")
                        logger.error(traceback.format_exc())
                        # 回退到使用掩码
                        heatmap_data = mask
                else:
                    # 使用掩码作为热力图基础
                    heatmap_data = mask

                # 创建输出文件名
                base_name = os.path.splitext(img_name)[0]

                # 创建三联图
                plt.figure(figsize=(15, 5))

                # 原图和提示点
                plt.subplot(1, 3, 1)
                plt.imshow(img)
                # 显示提示点
                for i in range(len(point_coords)):
                    color = 'r' if point_labels[i] == 1 else 'b'
                    plt.scatter(point_coords[i][0], point_coords[i][1], c=color, s=40, marker='*')
                plt.title('原图')
                plt.axis('off')

                # 分割结果
                plt.subplot(1, 3, 2)
                plt.imshow(img)
                mask_overlay = np.zeros_like(img, dtype=np.float32)
                mask_overlay[..., 0] = mask * 1.0  # 红色通道
                mask_overlay[..., 1] = mask * 0.6  # 绿色通道
                mask_overlay[..., 2] = mask * 0.0  # 蓝色通道
                plt.imshow(mask_overlay, alpha=0.5)
                plt.title('分割结果')
                plt.axis('off')

                # 热力图 - 使用不同的颜色映射和对比度设置
                plt.subplot(1, 3, 3)
                heatmap_img = plt.imshow(heatmap_data, cmap='jet', vmin=0, vmax=1)
                plt.colorbar(heatmap_img, fraction=0.046, pad=0.04)
                plt.title('分割概率热力图')
                plt.axis('off')

                # 保存三联图
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{base_name}_results.png"), dpi=200, bbox_inches='tight')
                plt.close()

                # 单独保存每个图像
                # 1. 原图和提示点
                plt.figure(figsize=(8, 8))
                plt.imshow(img)
                for i in range(len(point_coords)):
                    color = 'r' if point_labels[i] == 1 else 'b'
                    plt.scatter(point_coords[i][0], point_coords[i][1], c=color, s=40, marker='*')
                plt.title('原图')
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{base_name}_original.png"))
                plt.close()

                # 2. 分割结果
                plt.figure(figsize=(8, 8))
                plt.imshow(img)
                plt.imshow(mask, alpha=0.5, cmap='OrRd')
                plt.title('分割结果')
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{base_name}_segmentation.png"))
                plt.close()

                # 3. 热力图 - 尝试不同的颜色映射以得到更好的视觉效果
                plt.figure(figsize=(8, 8))
                plt.imshow(heatmap_data, cmap='jet', vmin=0, vmax=1)
                plt.colorbar(fraction=0.046, pad=0.04)
                plt.title('分割概率热力图')
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{base_name}_heatmap.png"))
                plt.close()

                # 尝试另一种颜色映射
                plt.figure(figsize=(8, 8))
                plt.imshow(heatmap_data, cmap='inferno', vmin=0, vmax=1)
                plt.colorbar(fraction=0.046, pad=0.04)
                plt.title('分割概率热力图 (Inferno)')
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{base_name}_heatmap_inferno.png"))
                plt.close()

                # 4. 热力图叠加在原图上
                plt.figure(figsize=(8, 8))
                plt.imshow(img)
                plt.imshow(heatmap_data, cmap='jet', alpha=0.7, vmin=0, vmax=1)
                plt.colorbar(fraction=0.046, pad=0.04)
                plt.title('热力图叠加')
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"{base_name}_overlay.png"))
                plt.close()

                # 保存二值掩码
                cv2.imwrite(os.path.join(output_dir, f"{base_name}_mask.png"),
                            (mask * 255).astype(np.uint8))

                logger.info(f"处理完成: {img_name}")

        except Exception as e:
            logger.error(f"处理图片 {img_path} 时出错: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            continue

    logger.info(f"预测完成！结果已保存到 {output_dir}")


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="评估SAM模型")
    parser.add_argument("--model_type", type=str, default="vit_b", choices=["vit_b", "vit_l", "vit_h"], help="模型类型")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="微调后的模型路径")
    parser.add_argument("--test_dir", type=str, default=None, help="测试数据目录")
    parser.add_argument("--pred_dir", type=str, default=None, help="要预测的图片文件夹")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--prompt_type", type=str, default="center", choices=["center", "grid", "random"],
                        help="提示类型")
    parser.add_argument("--output_dir", type=str, default="results", help="结果保存目录")
    parser.add_argument("--save_vis", action="store_true", help="是否保存可视化结果")
    parser.add_argument("--num_vis", type=int, default=10, help="要保存的可视化结果数量")
    parser.add_argument("--generate_heatmaps", action="store_true", help="是否生成热力图")
    parser.add_argument("--num_heatmaps", type=int, default=5, help="要生成的热力图数量")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="设备")
    args = parser.parse_args()

    # 检查模型文件是否存在
    if not os.path.exists(args.checkpoint_path):
        logger.error(f"模型文件不存在: {args.checkpoint_path}")
        return

    # 加载预训练模型
    logger.info(f"加载模型 {args.model_type} 从 {args.checkpoint_path}")
    try:
        # 首先加载基础模型
        sam = sam_model_registry[args.model_type]()
        sam.to(args.device)

        # 加载微调后的权重
        checkpoint = torch.load(args.checkpoint_path, map_location=args.device)

        # 检查是否是带有state_dict的完整检查点
        if "model_state_dict" in checkpoint:
            sam.load_state_dict(checkpoint["model_state_dict"])
        else:
            # 尝试直接加载
            sam.load_state_dict(checkpoint)

        logger.info("模型加载成功")
    except Exception as e:
        logger.error(f"加载模型时发生错误: {str(e)}")
        return

    # 判断操作模式：评估模式或预测模式
    if args.test_dir:
        # 评估模式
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
            mask_dir_names = ["targets", "masks", "test_targets"]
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

        # 查找测试数据目录
        test_img_dir, test_label_dir, test_target_dir = find_subdirs(args.test_dir)

        logger.info(f"测试图像目录: {test_img_dir}")
        logger.info(f"测试标签目录: {test_label_dir}")
        logger.info(f"测试掩码目录: {test_target_dir}")

        # 创建测试数据集
        test_dataset = SAMDataset(
            image_dir=test_img_dir if test_img_dir else os.path.join(args.test_dir, "images"),
            label_dir=test_label_dir if test_label_dir else os.path.join(args.test_dir, "labels"),
            target_dir=test_target_dir if test_target_dir else os.path.join(args.test_dir, "targets"),
            transform=transform_fn,
            prompt_type=args.prompt_type
        )

        # 打印数据集大小
        logger.info(f"测试数据集大小: {len(test_dataset)}")

        # 如果数据集为空，提前退出
        if len(test_dataset) == 0:
            logger.error("测试数据集为空，无法继续")
            return

        # 创建数据加载器
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=sam_collate_fn
        )

        # 评估模型
        metrics = evaluate_sam_model(
            model=sam,
            test_loader=test_loader,
            prompt_type=args.prompt_type,
            device=args.device,
            output_dir=args.output_dir,
            save_visualizations=args.save_vis,
            num_visualizations=args.num_vis,
            generate_heatmaps=args.generate_heatmaps,
            num_heatmaps=args.num_heatmaps
        )

        # 打印最终结果
        logger.info("评估完成！")
        logger.info(f"结果已保存到 {args.output_dir}")

    elif args.pred_dir:
        # 预测模式
        if not os.path.exists(args.pred_dir):
            logger.error(f"预测图片文件夹不存在: {args.pred_dir}")
            return

        # 预测文件夹中的图片
        predict_folder_images(
            model=sam,
            folder_path=args.pred_dir,
            output_dir=args.output_dir,
            prompt_type=args.prompt_type,
            device=args.device
        )

    else:
        logger.error("必须指定 --test_dir 或 --pred_dir 参数")
        return


class SAMAnalyzer:
    """SAM模型分析工具"""

    def __init__(self, model, device="cuda"):
        """
        初始化分析器

        Args:
            model: SAM模型
            device: 设备
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def analyze_parameters(self):
        """
        分析模型参数

        Returns:
            stats: 参数统计信息
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        # 按模块统计参数
        module_params = {}
        for name, module in self.model.named_children():
            params = sum(p.numel() for p in module.parameters())
            module_params[name] = {
                "total": params,
                "million": params / 1e6,
                "percent": params / total_params * 100
            }

        stats = {
            "total_params": total_params,
            "total_params_millions": total_params / 1e6,
            "trainable_params": trainable_params,
            "trainable_params_millions": trainable_params / 1e6,
            "trainable_percent": trainable_params / total_params * 100 if total_params > 0 else 0,
            "modules": module_params
        }

        return stats

    def analyze_performance_stats(self, metrics_dict):
        """
        分析性能统计信息

        Args:
            metrics_dict: 指标字典

        Returns:
            performance_stats: 性能统计信息
        """
        # 计算性能分析
        if "iou" in metrics_dict and metrics_dict["iou"] > 0:
            performance_stats = {
                "score": (metrics_dict["iou"] + metrics_dict["dice"] + metrics_dict["f1"]) / 3,
                "boundary_quality": metrics_dict["boundary_f1"],
                "region_quality": metrics_dict["iou"],
                "precision_recall_balance": abs(metrics_dict["precision"] - metrics_dict["recall"]),
                "general_quality": (metrics_dict["iou"] + metrics_dict["dice"] + metrics_dict["f1"] + metrics_dict[
                    "boundary_f1"]) / 4
            }
        else:
            performance_stats = {}

        return performance_stats

    def generate_model_report(self, output_dir, metrics_dict=None):
        """
        生成模型报告

        Args:
            output_dir: 输出目录
            metrics_dict: 指标字典（可选）

        Returns:
            report: 报告字典
        """
        os.makedirs(output_dir, exist_ok=True)

        # 分析参数
        parameter_stats = self.analyze_parameters()

        # 分析性能（如果有指标）
        performance_stats = {}
        if metrics_dict:
            performance_stats = self.analyze_performance_stats(metrics_dict)

        # 创建报告
        report = {
            "model_info": {
                "type": type(self.model).__name__,
                "parameter_stats": parameter_stats,
            },
            "performance_stats": performance_stats
        }

        # 保存报告为JSON
        with open(os.path.join(output_dir, "model_report.json"), "w") as f:
            json.dump(report, f, indent=4)

        # 生成HTML报告
        self._generate_html_report(report, os.path.join(output_dir, "model_report.html"))

        return report

    def _generate_html_report(self, report, output_path):
        """
        生成HTML报告

        Args:
            report: 报告字典
            output_path: 输出路径
        """
        html = """
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>SAM Model Analysis Report</title>
                <style>
                    body {
                        font-family: Arial, sans-serif;
                        margin: 0;
                        padding: 20px;
                        color: #333;
                    }
                    .container {
                        max-width: 1200px;
                        margin: 0 auto;
                    }
                    h1, h2, h3, h4 {
                        color: #2c3e50;
                    }
                    .card {
                        background: #fff;
                        border-radius: 8px;
                        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
                        padding: 20px;
                        margin-bottom: 20px;
                    }
                    .stat {
                        display: flex;
                        justify-content: space-between;
                        margin-bottom: 10px;
                        padding: 10px;
                        background: #f8f9fa;
                        border-radius: 4px;
                    }
                    .stat-name {
                        font-weight: bold;
                    }
                    .progress-bar {
                        width: 100%;
                        background-color: #e9ecef;
                        border-radius: 4px;
                        margin-top: 5px;
                    }
                    .progress {
                        height: 10px;
                        border-radius: 4px;
                        background-color: #4c6ef5;
                    }
                    table {
                        width: 100%;
                        border-collapse: collapse;
                    }
                    th, td {
                        border: 1px solid #ddd;
                        padding: 8px;
                        text-align: left;
                    }
                    th {
                        background-color: #f2f2f2;
                    }
                    tr:nth-child(even) {
                        background-color: #f9f9f9;
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>SAM Model Analysis Report</h1>
            """

        # 添加模型信息
        html += """
                    <div class="card">
                        <h2>Model Information</h2>
                        <div class="stat">
                            <span class="stat-name">Model Type:</span>
                            <span>{}</span>
                        </div>
                    </div>
            """.format(report["model_info"]["type"])

        # 添加参数统计
        html += """
                    <div class="card">
                        <h2>Parameter Statistics</h2>
                        <div class="stat">
                            <span class="stat-name">Total Parameters:</span>
                            <span>{:,.2f}M ({:,})</span>
                        </div>
                        <div class="stat">
                            <span class="stat-name">Trainable Parameters:</span>
                            <span>{:,.2f}M ({:,})</span>
                        </div>
                        <div class="stat">
                            <span class="stat-name">Trainable Percentage:</span>
                            <span>{:.2f}%</span>
                            <div class="progress-bar">
                                <div class="progress" style="width: {}%;"></div>
                            </div>
                        </div>

                        <h3>Module Parameters</h3>
                        <table>
                            <tr>
                                <th>Module</th>
                                <th>Parameters</th>
                                <th>% of Total</th>
                            </tr>
            """.format(
            report["model_info"]["parameter_stats"]["total_params_millions"],
            report["model_info"]["parameter_stats"]["total_params"],
            report["model_info"]["parameter_stats"]["trainable_params_millions"],
            report["model_info"]["parameter_stats"]["trainable_params"],
            report["model_info"]["parameter_stats"]["trainable_percent"],
            report["model_info"]["parameter_stats"]["trainable_percent"]
        )

        # 添加模块参数
        for module_name, module_stat in report["model_info"]["parameter_stats"]["modules"].items():
            html += """
                            <tr>
                                <td>{}</td>
                                <td>{:,.2f}M</td>
                                <td>{:.2f}%</td>
                            </tr>
                """.format(module_name, module_stat["million"], module_stat["percent"])

        html += """
                        </table>
                    </div>
            """

        # 添加性能统计
        if report["performance_stats"]:
            html += """
                    <div class="card">
                        <h2>Performance Statistics</h2>
                """

            for metric_name, metric_value in report["performance_stats"].items():
                width = min(100, max(0, metric_value * 100))
                html += """
                        <div class="stat">
                            <span class="stat-name">{}</span>
                            <span>{:.4f}</span>
                            <div class="progress-bar">
                                <div class="progress" style="width: {}%;"></div>
                            </div>
                        </div>
                    """.format(metric_name.replace("_", " ").title(), metric_value, width)

            html += """
                    </div>
                """

        html += """
                </div>
            </body>
            </html>
            """

        with open(output_path, "w") as f:
            f.write(html)


def generate_model_visualization(model, output_dir):
    """
    生成模型的可视化图表

    Args:
        model: SAM模型
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    # 统计每层参数量
    layer_names = []
    layer_params = []

    for name, module in model.named_modules():
        if hasattr(module, 'weight') and module.weight is not None:
            layer_params.append(module.weight.numel())
            layer_names.append(name)

    # 按参数量排序（仅选最大的15个）
    if len(layer_names) > 15:
        sorted_indices = np.argsort(layer_params)[::-1][:15]
        layer_names = [layer_names[i] for i in sorted_indices]
        layer_params = [layer_params[i] for i in sorted_indices]

    # 绘制参数分布图
    plt.figure(figsize=(12, 6))
    bars = plt.barh(range(len(layer_names)), [p / 1e6 for p in layer_params], color='skyblue')
    plt.yticks(range(len(layer_names)), layer_names)
    plt.xlabel('Parameters (Millions)')
    plt.title('Model Parameters Distribution')
    plt.grid(axis='x', linestyle='--', alpha=0.7)

    # 添加参数值标签
    for i, bar in enumerate(bars):
        plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{layer_params[i] / 1e6:.2f}M',
                 va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'parameters_distribution.png'), dpi=300)
    plt.close()

    # 绘制模型结构概览（模块级别）
    module_names = []
    module_params = []

    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        module_names.append(name)
        module_params.append(params)

    # 将参数转换为百分比
    total_params = sum(module_params)
    module_percentages = [p / total_params * 100 for p in module_params]

    # 绘制饼图
    plt.figure(figsize=(10, 8))
    wedges, texts, autotexts = plt.pie(module_percentages,
                                       labels=module_names,
                                       autopct='%1.1f%%',
                                       textprops={'fontsize': 9},
                                       shadow=True,
                                       startangle=90)

    # 改进文本对比度
    for text in texts:
        text.set_color('black')
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(8)

    plt.axis('equal')
    plt.title('Model Architecture (Parameter Distribution)')
    plt.savefig(os.path.join(output_dir, 'architecture_distribution.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    main()