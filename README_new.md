# Segment Anything Model (SAM) 微调与推理项目

本项目基于 Meta AI 的 Segment Anything Model (SAM)，实现了模型微调和推理功能，用于自定义图像分割任务。

## 项目特点

- 支持 SAM 模型的微调训练
- 提供完整的推理功能
- 支持多种输入格式（点、框、文本提示）
- 包含数据预处理和评估工具
- 提供详细的训练和推理示例

## 环境要求

- Python >= 3.8
- PyTorch >= 1.7
- CUDA 支持（推荐）

## 安装步骤

1. 克隆仓库：
```bash
git clone [repository_url]
cd segment_PDC_1
```

2. 安装依赖：
```bash
pip install -e .
pip install opencv-python pycocotools matplotlib onnxruntime onnx
```

3. 下载预训练模型：
```bash
# 下载 ViT-B 模型（推荐）
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

## 项目结构

```
├── train_sam_model.py      # 模型训练脚本
├── predict.py              # 模型推理脚本
├── filter_dataset.py       # 数据集处理工具
├── segment_anything/       # SAM 模型核心代码
├── scripts/               # 辅助脚本
├── notebooks/             # 示例笔记本
├── demo/                  # 演示应用
└── checkpoints/           # 模型检查点
```

## 使用方法

### 1. 模型训练

```python
python train_sam_model.py --checkpoint sam_vit_b_01ec64.pth --train-data [训练数据路径]
```

### 2. 模型推理

```python
python predict.py --checkpoint [模型路径] --input [输入图像] --output [输出路径]
```

### 3. 数据集处理

```python
python filter_dataset.py --input [数据集路径] --output [输出路径]
```

## 主要功能

1. **模型训练**
   - 支持自定义数据集训练
   - 提供多种训练参数配置
   - 支持断点续训

2. **模型推理**
   - 支持多种输入提示方式
   - 提供批量处理功能
   - 支持结果可视化

3. **数据处理**
   - 支持多种数据格式转换
   - 提供数据增强功能
   - 支持数据集划分

## 注意事项

- 确保有足够的 GPU 内存进行训练
- 建议使用虚拟环境运行项目
- 请遵守数据使用许可协议

## 许可证

本项目采用 Apache 2.0 许可证。详见 [LICENSE](LICENSE) 文件。

## 贡献指南

欢迎提交 Issue 和 Pull Request。详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 引用

如果您在研究中使用了本项目，请引用：

```bibtex
@article{kirillov2023segany,
  title={Segment Anything},
  author={Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  journal={arXiv:2304.02643},
  year={2023}
}
``` 