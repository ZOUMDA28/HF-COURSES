
<img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-2.x-orange" alt="PyTorch">
<img src="https://img.shields.io/badge/HuggingFace-Transformers-yellow" alt="Transformers">
<img src="https://img.shields.io/badge/Jupyter-Notebook-red" alt="Jupyter">
<img src="https://img.shields.io/badge/License-MIT-green" alt="License">

# 🖼️ 计算机视觉教程（中文版）

基于 Hugging Face Computer Vision Course 的完整中文教程，覆盖从基础 CNN 到最新扩散模型、多模态大模型的全套实践内容。

> **版本**：v1.0.0 ｜ **更新日期**：2026-08-20 ｜ **运行环境**：`llm`（conda）
>
> 本教程包含 **31 个动手 Notebook**，全部由原英文版本逐单元格翻译而成，代码、图片与结构完全保留，仅将文本说明翻译为中文并补充中文注释。

## 📑 内容导航

| 单元 | 主题 | Notebook 数 | 关键内容 | 状态 |
|------|------|------------|----------|------|
| [Unit 1 - 基础](unit1-fundamentals/) | 计算机视觉基础 | 0 | CV 基础概念与任务 | ✅ |
| [Unit 2 - CNN](unit2-cnns/) | 卷积神经网络 | 2 | ResNet/VGG 迁移学习与微调 | ✅ |
| [Unit 3 - ViT](unit3-vit/) | 视觉 Transformer | 8 | DETR/Swin/LoRA/蒸馏/分割 | ✅ |
| [Unit 4 - 多模态](unit4-multimodal/) | 多模态模型 | 6 | CLIP 系列/ClipCrop/微调 | ✅ |
| [Unit 5 - 生成模型](unit5-generative/) | 生成模型 | 1 | CycleGAN 跨域转换 | ✅ |
| [Unit 6 - 基础CV任务](unit6-basic-cv/) | 基础 CV 任务 | 1 | SAM 自定义数据集微调 | ✅ |
| [Unit 7 - 视频](unit7-video/) | 视频处理 | 1 | ViViT 视频分类微调 | ✅ |
| [Unit 8 - 3D视觉](unit8-3d-vision/) | 3D 视觉与重建 | 0 | 3D 视觉理论 | ✅ |
| [Unit 9 - 优化](unit9-optimization/) | 模型优化 | 7 | torch.compile/TensorRT/ONNX/Edge TPU | ✅ |
| [Unit 10 - 合成数据](unit10-synthetic/) | 合成数据创建 | 5 | BlenderProc/BLIP-2/OWL-V2/SDXL | ✅ |
| [Unit 11 - 零样本](unit11-zero-shot/) | 零样本 CV | 0 | 零样本学习理论 | ✅ |
| [Unit 12 - 伦理](unit12-ethics/) | 伦理与偏见 | 0 | AI 伦理与偏见 | ✅ |
| [Unit 13 - 展望](unit13-outlook/) | 展望 | 0 | 前沿综述 | ✅ |

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建并激活 llm 环境
conda create -n llm python=3.10 -y
conda activate llm

# 安装核心依赖
pip install torch torchvision transformers diffusers accelerate jupyter

# 安装单元 2-3 所需
pip install timm

# 安装单元 4 所需
pip install open-clip-torch

# 安装单元 9 优化所需
pip install onnx onnxruntime openvino optimum tensorrt

# 安装单元 10 合成数据所需
pip install diffusers transformers accelerate scipy
```

### 2. 启动 Jupyter

```bash
conda activate llm
cd computer-vision
jupyter notebook
```

### 3. 选择内核

打开任意 `.ipynb` 后：
- 菜单 `Kernel → Change kernel` → 选择 `llm` 或 `Python 3 (ipykernel)`
- 每个 notebook 开头的「环境检查」代码块会自动验证环境

## 📚 学习路径推荐

### 入门路线
```
Unit 1 (基础) → Unit 2 (CNN) → Unit 3 (ViT) → Unit 4 (多模态)
```

### 进阶路线
```
Unit 3 (ViT) → Unit 5 (生成模型) → Unit 10 (合成数据) → Unit 9 (优化)
```

### 专项路线
- **检测与分割**：Unit 3 → DETR + Fine-tuning ViT + transfer-learning-segmentation + Unit 6 (SAM)
- **生成与合成**：Unit 5 (CycleGAN) → Unit 10 (合成数据)
- **模型部署**：Unit 9 (全部 7 个 notebook)
- **多模态**：Unit 4 (全部 6 个 notebook)

## 🛠️ 各单元详情

### Unit 2：卷积神经网络（2 个 notebook）

| Notebook | 主题 | 核心技术 |
|----------|------|----------|
| [timm_Resnet.ipynb](unit2-cnns/timm_Resnet.ipynb) | ResNet18 迁移学习 | timm, ResNet18, CIFAR-10, 数据增强 |
| [transfer_learning_vgg19.ipynb](unit2-cnns/transfer_learning_vgg19.ipynb) | VGG19 迁移学习 | VGG19, 预训练权重, 特征提取 |

### Unit 3：视觉 Transformer（8 个 notebook）

| Notebook | 主题 | 核心技术 |
|----------|------|----------|
| [DETR.ipynb](unit3-vit/DETR.ipynb) | DETR 目标检测 | DETR, Transformer, 目标检测 |
| [Swin.ipynb](unit3-vit/Swin.ipynb) | Swin Transformer | Swin, 层级化 ViT, 窗口注意力 |
| [LoRA-Image-Classification.ipynb](unit3-vit/LoRA-Image-Classification.ipynb) | LoRA 图像分类 | LoRA, 低秩适配, 高效微调 |
| [Fine-tuning_ViT_for_Object_Detection.ipynb](unit3-vit/Fine-tuning_ViT_for_Object_Detection.ipynb) | ViT 目标检测微调 | ViT, 目标检测, 微调 |
| [KnowledgeDistillation.ipynb](unit3-vit/KnowledgeDistillation.ipynb) | 知识蒸馏 | 教师-学生, 模型压缩 |
| [fine-tuning-multilabel-image-classification.ipynb](unit3-vit/fine-tuning-multilabel-image-classification.ipynb) | 多标签分类 | 多标签, ViT 微调 |
| [transfer-learning-image-classification.ipynb](unit3-vit/transfer-learning-image-classification.ipynb) | 迁移学习分类 | 迁移学习, 图像分类 |
| [transfer-learning-segmentation.ipynb](unit3-vit/transfer-learning-segmentation.ipynb) | 迁移学习分割 | 语义分割, 迁移学习 |

### Unit 4：多模态模型（6 个 notebook）

| Notebook | 主题 | 核心技术 |
|----------|------|----------|
| [ClipCrop.ipynb](unit4-multimodal/ClipCrop.ipynb) | ClipCrop 裁剪 | CLIP, 智能裁剪 |
| [Clip_finetune.ipynb](unit4-multimodal/Clip_finetune.ipynb) | CLIP 微调 | CLIP, 对比学习 |
| [Clustering_with_CLIP.ipynb](unit4-multimodal/CLIP-and-relatives/Clustering_with_CLIP.ipynb) | CLIP 聚类 | CLIP 嵌入, 聚类 |
| [Image_classification_with_CLIP.ipynb](unit4-multimodal/CLIP-and-relatives/Image_classification_with_CLIP.ipynb) | CLIP 分类 | CLIP, 零样本分类 |
| [Image_retrieval_with_prompts.ipynb](unit4-multimodal/CLIP-and-relatives/Image_retrieval_with_prompts.ipynb) | CLIP 检索 | CLIP, 文本检索 |
| [Image_similarity.ipynb](unit4-multimodal/CLIP-and-relatives/Image_similarity.ipynb) | CLIP 相似度 | CLIP, 嵌入相似度 |

### Unit 9：模型优化（7 个 notebook）

| Notebook | 主题 | 核心技术 |
|----------|------|----------|
| [torch.ipynb](unit9-optimization/torch.ipynb) | PyTorch 优化 | torch.compile |
| [tmo.ipynb](unit9-optimization/tmo.ipynb) | 训练内存优化 | TMO, 内存分析 |
| [tensorrt.ipynb](unit9-optimization/tensorrt.ipynb) | TensorRT | TensorRT, 推理加速 |
| [onnx.ipynb](unit9-optimization/onnx.ipynb) | ONNX | ONNX Runtime, 模型转换 |
| [openvino.ipynb](unit9-optimization/openvino.ipynb) | OpenVINO | OpenVINO, 英特尔硬件优化 |
| [optimum.ipynb](unit9-optimization/optimum.ipynb) | Optimum | HuggingFace Optimum, 量化 |
| [edge_tpu.ipynb](unit9-optimization/edge_tpu.ipynb) | Edge TPU | Edge TPU, 边缘部署 |

### Unit 10：合成数据（5 个 notebook）

| Notebook | 主题 | 核心技术 |
|----------|------|----------|
| [blenderproc_examples.ipynb](unit10-synthetic/blenderproc_examples.ipynb) | BlenderProc | BlenderProc, 3D 渲染 |
| [image_labeling_BLIP_2.ipynb](unit10-synthetic/image_labeling_BLIP_2.ipynb) | BLIP-2 标注 | BLIP-2, 自动标注 |
| [OWLV2_labeled_image_dataset.ipynb](unit10-synthetic/OWLV2_labeled_image_dataset.ipynb) | OWL-V2 标注 | OWL-V2, 开放词汇检测 |
| [synthetic_data_creation_sdxl_turbo.ipynb](unit10-synthetic/synthetic_data_creation_sdxl_turbo.ipynb) | SDXL Turbo | SDXL Turbo, 实时生成 |
| [Synthetic_lung_images.ipynb](unit10-synthetic/Synthetic_lung_images.ipynb) | 医学图像合成 | 医学图像, 扩散模型 |

## ⚠️ 注意事项

1. **首次运行**：部分 notebook 需要从 Hugging Face Hub 下载预训练模型（数 MB 到数 GB 不等），请耐心等待。
2. **GPU 推荐**：建议使用 GPU 运行训练 notebook（Unit 2、3、5、7、9、10）。CPU 也能运行，但速度显著较慢。
3. **显存不足**：可减小 batch_size 或使用 `fp16` 混合精度训练。
4. **依赖安装**：每个 notebook 开头的「依赖检查」代码块会自动检测并安装缺失的包。

## 📖 关于翻译

本教程由 [Hugging Face Computer Vision Course](https://huggingface.co/course/chapters/zh/1) 的英文原版翻译而来。翻译采用**逐单元格**方式：
- ✅ 代码完全保留，零修改
- ✅ 图片按原位置保留
- ✅ 文本说明翻译为中文
- ✅ 专业术语保留英文（ViT、CLIP、LoRA、SAM 等）
- ✅ 代码单元格追加中文注释

## 📄 License

本教程内容基于 Hugging Face Computer Vision Course，遵循原始许可协议使用。
