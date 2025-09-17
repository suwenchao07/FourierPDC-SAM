## Latest updates -- SAM 2: Segment Anything in Images and Videos

Please check out our new release on [**Segment Anything Model 2 (SAM 2)**](https://github.com/facebookresearch/segment-anything-2).

* SAM 2 code: https://github.com/facebookresearch/segment-anything-2
* SAM 2 demo: https://sam2.metademolab.com/
* SAM 2 paper: https://arxiv.org/abs/2408.00714

 ![SAM 2 architecture](https://github.com/facebookresearch/segment-anything-2/blob/main/assets/model_diagram.png?raw=true)

**Segment Anything Model 2 (SAM 2)** is a foundation model towards solving promptable visual segmentation in images and videos. We extend SAM to video by considering images as a video with a single frame. The model design is a simple transformer architecture with streaming memory for real-time video processing. We build a model-in-the-loop data engine, which improves model and data via user interaction, to collect [**our SA-V dataset**](https://ai.meta.com/datasets/segment-anything-video), the largest video segmentation dataset to date. SAM 2 trained on our data provides strong performance across a wide range of tasks and visual domains.

# Segment Anything

**[Meta AI Research, FAIR](https://ai.facebook.com/research/)**

[Alexander Kirillov](https://alexander-kirillov.github.io/), [Eric Mintun](https://ericmintun.github.io/), [Nikhila Ravi](https://nikhilaravi.com/), [Hanzi Mao](https://hanzimao.me/), Chloe Rolland, Laura Gustafson, [Tete Xiao](https://tetexiao.com), [Spencer Whitehead](https://www.spencerwhitehead.com/), Alex Berg, Wan-Yen Lo, [Piotr Dollar](https://pdollar.github.io/), [Ross Girshick](https://www.rossgirshick.info/)

[[`Paper`](https://ai.facebook.com/research/publications/segment-anything/)] [[`Project`](https://segment-anything.com/)] [[`Demo`](https://segment-anything.com/demo)] [[`Dataset`](https://segment-anything.com/dataset/index.html)] [[`Blog`](https://ai.facebook.com/blog/segment-anything-foundation-model-image-segmentation/)] [[`BibTeX`](#citing-segment-anything)]

![SAM design](assets/model_diagram.png?raw=true)

The **Segment Anything Model (SAM)** produces high quality object masks from input prompts such as points or boxes, and it can be used to generate masks for all objects in an image. It has been trained on a [dataset](https://segment-anything.com/dataset/index.html) of 11 million images and 1.1 billion masks, and has strong zero-shot performance on a variety of segmentation tasks.

<p float="left">
  <img src="assets/masks1.png?raw=true" width="37.25%" />
  <img src="assets/masks2.jpg?raw=true" width="61.5%" /> 
</p>

## Installation

The code requires `python>=3.8`, as well as `pytorch>=1.7` and `torchvision>=0.8`. Please follow the instructions [here](https://pytorch.org/get-started/locally/) to install both PyTorch and TorchVision dependencies. Installing both PyTorch and TorchVision with CUDA support is strongly recommended.

Install Segment Anything:

```
pip install git+https://github.com/facebookresearch/segment-anything.git
```

or clone the repository locally and install with

```
git clone git@github.com:facebookresearch/segment-anything.git
cd segment-anything; pip install -e .
```

The following optional dependencies are necessary for mask post-processing, saving masks in COCO format, the example notebooks, and exporting the model in ONNX format. `jupyter` is also required to run the example notebooks.

```
pip install opencv-python pycocotools matplotlib onnxruntime onnx
```

## <a name="GettingStarted"></a>Getting Started

First download a [model checkpoint](#model-checkpoints). Then the model can be used in just a few lines to get masks from a given prompt:

```
from segment_anything import SamPredictor, sam_model_registry
sam = sam_model_registry["<model_type>"](checkpoint="<path/to/checkpoint>")
predictor = SamPredictor(sam)
predictor.set_image(<your_image>)
masks, _, _ = predictor.predict(<input_prompts>)
```

or generate masks for an entire image:

```
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
sam = sam_model_registry["<model_type>"](checkpoint="<path/to/checkpoint>")
mask_generator = SamAutomaticMaskGenerator(sam)
masks = mask_generator.generate(<your_image>)
```

Additionally, masks can be generated for images from the command line:

```
python scripts/amg.py --checkpoint <path/to/checkpoint> --model-type <model_type> --input <image_or_folder> --output <path/to/output>
```

See the examples notebooks on [using SAM with prompts](/notebooks/predictor_example.ipynb) and [automatically generating masks](/notebooks/automatic_mask_generator_example.ipynb) for more details.

<p float="left">
  <img src="assets/notebook1.png?raw=true" width="49.1%" />
  <img src="assets/notebook2.png?raw=true" width="48.9%" />
</p>

## ONNX Export

SAM's lightweight mask decoder can be exported to ONNX format so that it can be run in any environment that supports ONNX runtime, such as in-browser as showcased in the [demo](https://segment-anything.com/demo). Export the model with

```
python scripts/export_onnx_model.py --checkpoint <path/to/checkpoint> --model-type <model_type> --output <path/to/output>
```

See the [example notebook](https://github.com/facebookresearch/segment-anything/blob/main/notebooks/onnx_model_example.ipynb) for details on how to combine image preprocessing via SAM's backbone with mask prediction using the ONNX model. It is recommended to use the latest stable version of PyTorch for ONNX export.

### Web demo

The `demo/` folder has a simple one page React app which shows how to run mask prediction with the exported ONNX model in a web browser with multithreading. Please see [`demo/README.md`](https://github.com/facebookresearch/segment-anything/blob/main/demo/README.md) for more details.

## <a name="Models"></a>Model Checkpoints

Three model versions of the model are available with different backbone sizes. These models can be instantiated by running

```
from segment_anything import sam_model_registry
sam = sam_model_registry["<model_type>"](checkpoint="<path/to/checkpoint>")
```

Click the links below to download the checkpoint for the corresponding model type.

- **`default` or `vit_h`: [ViT-H SAM model.](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)**
- `vit_l`: [ViT-L SAM model.](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth)
- `vit_b`: [ViT-B SAM model.](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)

## Dataset

See [here](https://ai.facebook.com/datasets/segment-anything/) for an overview of the datastet. The dataset can be downloaded [here](https://ai.facebook.com/datasets/segment-anything-downloads/). By downloading the datasets you agree that you have read and accepted the terms of the SA-1B Dataset Research License.

We save masks per image as a json file. It can be loaded as a dictionary in python in the below format.

```python
{
    "image"                 : image_info,
    "annotations"           : [annotation],
}

image_info {
    "image_id"              : int,              # Image id
    "width"                 : int,              # Image width
    "height"                : int,              # Image height
    "file_name"             : str,              # Image filename
}

annotation {
    "id"                    : int,              # Annotation id
    "segmentation"          : dict,             # Mask saved in COCO RLE format.
    "bbox"                  : [x, y, w, h],     # The box around the mask, in XYWH format
    "area"                  : int,              # The area in pixels of the mask
    "predicted_iou"         : float,            # The model's own prediction of the mask's quality
    "stability_score"       : float,            # A measure of the mask's quality
    "crop_box"              : [x, y, w, h],     # The crop of the image used to generate the mask, in XYWH format
    "point_coords"          : [[x, y]],         # The point coordinates input to the model to generate the mask
}
```

Image ids can be found in sa_images_ids.txt which can be downloaded using the above [link](https://ai.facebook.com/datasets/segment-anything-downloads/) as well.

To decode a mask in COCO RLE format into binary:

```
from pycocotools import mask as mask_utils
mask = mask_utils.decode(annotation["segmentation"])
```

See [here](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/mask.py) for more instructions to manipulate masks stored in RLE format.

## License

The model is licensed under the [Apache 2.0 license](LICENSE).

## Contributing

See [contributing](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## Contributors

The Segment Anything project was made possible with the help of many contributors (alphabetical):

Aaron Adcock, Vaibhav Aggarwal, Morteza Behrooz, Cheng-Yang Fu, Ashley Gabriel, Ahuva Goldstand, Allen Goodman, Sumanth Gurram, Jiabo Hu, Somya Jain, Devansh Kukreja, Robert Kuo, Joshua Lane, Yanghao Li, Lilian Luong, Jitendra Malik, Mallika Malhotra, William Ngan, Omkar Parkhi, Nikhil Raina, Dirk Rowe, Neil Sejoor, Vanessa Stark, Bala Varadarajan, Bram Wasti, Zachary Winstrom

## Citing Segment Anything

If you use SAM or SA-1B in your research, please use the following BibTeX entry.

```
@article{kirillov2023segany,
  title={Segment Anything},
  author={Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  journal={arXiv:2304.02643},
  year={2023}
}
```

# SAM 模型微调与推理

本项目基于Meta AI的Segment Anything Model (SAM)，实现了模型微调和推理功能，用于自定义图像分割任务。

## 项目结构

```
├── train                    # 训练数据集
│   ├── images               # 训练图像
│   ├── labels               # 训练标签 (JSON格式)
│   └── targets              # 训练目标掩码 (可选)
├── test                     # 测试数据集
│   ├── images               # 测试图像
│   ├── labels               # 测试标签 (JSON格式)
│   └── targets              # 测试目标掩码 (可选)
├── train_sam_model.py       # 训练脚本
├── inference.py             # 推理脚本
└── README.md                # 项目说明
```

## 环境准备

1. 安装依赖库：

```bash
pip install torch torchvision opencv-python matplotlib pycocotools tqdm
```

2. 安装 Segment Anything 库：

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

3. 下载预训练的SAM模型权重：

```bash
# SAM ViT-B模型 (推荐，较小)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# SAM ViT-L模型 (中等大小)
# wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth

# SAM ViT-H模型 (最大，最准确)
# wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

## 数据准备

### 数据格式

训练和测试数据集需要按照以下结构组织：

1. `train/images` 和 `test/images` 目录包含训练和测试图像，格式为 JPG、PNG 等。

2. `train/labels` 和 `test/labels` 目录包含与图像对应的标签文件，格式为 JSON。每个标签文件命名应与图像文件相对应（例如：`image1.jpg` 对应 `image1.json`）。

3. 标签文件的JSON格式应包含如下结构：

```json
{
    "image": {
        "image_id": "image1",
        "width": 800,
        "height": 600,
        "file_name": "image1.jpg"
    },
    "annotations": [
        {
            "id": 1,
            "segmentation": {
                "size": [600, 800],
                "counts": "..."  # COCO RLE格式的掩码
            },
            "bbox": [x, y, width, height],
            "point_coords": [[x, y]],  # 可选，提示点坐标
            "predicted_iou": 0.98,  # 可选
            "stability_score": 0.95  # 可选
        },
        ...
    ]
}
```

## 训练模型

使用 `train_sam_model.py` 脚本来微调SAM模型：

```bash
python train_sam_model.py
```

主要参数配置 (在脚本内部修改)：

- `model_type`: 模型类型，可选 "vit_b"、"vit_l" 或 "vit_h"
- `checkpoint_path`: 预训练模型路径
- `train_dir`: 训练数据集目录
- `test_dir`: 测试数据集目录
- `batch_size`: 批量大小
- `epochs`: 训练轮数
- `learning_rate`: 学习率
- `prompt_type`: 提示类型，可选 "point"、"box" 或 "mask"

## 模型推理

使用 `inference.py` 脚本对新图像进行分割：

```bash
python inference.py --model-type vit_b --checkpoint checkpoints/sam_vit_b_best.pth --image-dir test/images --output-dir outputs --prompt-type point
```

主要参数：

- `--model-type`: 模型类型，可选 "vit_b"、"vit_l" 或 "vit_h"
- `--checkpoint`: 模型检查点路径
- `--image-dir`: 输入图像目录
- `--output-dir`: 输出结果保存目录
- `--prompt-type`: 提示类型，可选 "point" 或 "box"
- `--device`: 运行设备，默认 "cuda" (如可用)

## 训练技巧

1. **数据量**：SAM模型微调通常需要较少的数据就能达到不错的效果，几十到几百张图像通常足够。

2. **提示选择**：
   - 对于点提示，可以用物体中心或特征明显的区域作为提示点
   - 对于边界框提示，确保边界框紧密包围目标对象

3. **学习率**：建议使用小学习率（如1e-5）进行微调，避免破坏预训练模型的知识

4. **优化策略**：
   - 可以只优化模型的部分层（如mask_decoder）以加速训练
   - 使用学习率调度器来动态调整学习率

## 注意事项

1. SAM是一个大型模型，训练和推理需要较高的GPU内存。如果GPU内存受限：
   - 使用较小的模型（vit_b 而非 vit_h）
   - 减小批量大小
   - 考虑冻结模型的部分层

2. 对于大尺寸图像，可能需要在推理前进行裁剪或缩放处理。

3. 建议使用点提示或边界框提示进行训练和推理，这些提示类型通常比掩码提示更易于提供和使用。
