import os
import sys
import torch
from train_sam_model import SAMDataset, finetune_sam
from torch.utils.data import DataLoader
from torchvision import transforms
import logging

# 设置日志级别为DEBUG以获取更多信息
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("test_training.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger()

def main():
    # 测试配置
    model_type = "vit_b"
    checkpoint_path = "sam_vit_b_01ec64.pth"
    train_dir = "train"
    test_dir = "test"
    batch_size = 2
    epochs = 1  # 只运行一个epoch进行测试
    learning_rate = 1e-5
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompt_type = "point"
    save_dir = "test_checkpoints"
    
    logger.info(f"设备: {device}")
    logger.info(f"模型类型: {model_type}")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 数据转换
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((1024, 1024)),  # SAM模型期望输入大小为1024x1024
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = SAMDataset(
        image_dir=os.path.join(train_dir, "images"),
        label_dir=os.path.join(train_dir, "labels"),
        target_dir=os.path.join(train_dir, "targets"),
        transform=transform,
        prompt_type=prompt_type
    )
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # 测试数据集的第一个批次
    logger.info("测试数据集的第一个批次...")
    for i, batch in enumerate(train_loader):
        logger.info(f"批次 {i} 的内容:")
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                logger.info(f"  {k}: 形状={v.shape}, 类型={v.dtype}")
            else:
                logger.info(f"  {k}: 类型={type(v)}")
                
        # 只检查第一个批次
        if i == 0:
            # 检查掩码是否为空
            if batch["masks"].numel() == 0 or batch["masks"].shape[1] == 0:
                logger.warning("警告: 批次中的掩码为空!")
            
            # 检查提示点是否为空
            if batch["prompts"].numel() == 0:
                logger.warning("警告: 批次中的提示点为空!")
                
            # 可视化掩码（如果有）
            if batch["masks"].numel() > 0 and batch["masks"].shape[1] > 0:
                import matplotlib.pyplot as plt
                import numpy as np
                
                for j in range(min(batch["masks"].shape[0], 2)):  # 只显示前2个样本
                    if batch["masks"][j].numel() > 0 and batch["masks"][j].sum() > 0:
                        # 显示图像和掩码
                        img = batch["image"][j].permute(1, 2, 0).numpy()  # [H, W, C]
                        # 反归一化
                        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                        img = np.clip(img, 0, 1)
                        
                        plt.figure(figsize=(12, 6))
                        plt.subplot(1, 2, 1)
                        plt.imshow(img)
                        plt.title("图像")
                        
                        # 显示第一个掩码
                        if batch["masks"][j, 0].sum() > 0:
                            plt.subplot(1, 2, 2)
                            plt.imshow(batch["masks"][j, 0].numpy(), cmap='gray')
                            plt.title("掩码")
                            
                        plt.savefig(f"test_sample_{j}.png")
                        plt.close()
                        logger.info(f"已保存样本 {j} 的可视化到 test_sample_{j}.png")
        
        if i >= 2:  # 只检查前3个批次
            break
    
    # 尝试进行训练
    logger.info("尝试进行训练...")
    try:
        sam = finetune_sam(
            model_type=model_type,
            checkpoint_path=checkpoint_path,
            train_loader=train_loader,
            val_loader=None,
            prompt_type=prompt_type,
            epochs=epochs,
            learning_rate=learning_rate,
            save_dir=save_dir,
            device=device
        )
        logger.info("测试训练成功完成!")
    except Exception as e:
        logger.error(f"训练时发生错误: {str(e)}")
        logger.error(f"错误类型: {type(e).__name__}")
        import traceback
        logger.error(traceback.format_exc())
    
    logger.info("测试完成!")

if __name__ == "__main__":
    main() 