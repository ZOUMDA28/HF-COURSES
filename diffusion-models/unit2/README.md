# Unit 2：微调、引导与条件化

欢迎来到 Hugging Face 扩散模型课程的 Unit 2！在本单元中，你将学习如何以新方式使用并改造预训练扩散模型，并了解如何创建以额外输入作为**条件（conditioning）**来控制生成过程的扩散模型。

## 开始本单元 🚀

本单元的学习步骤如下：

- 请确保你已[注册本课程](https://huggingface.us17.list-manage.com/subscribe?u=7f57e683fa28b51bfc493d048&id=ef963b4162)，以便在新资料发布时收到通知。
- 阅读下面的材料，概览本单元的关键思想。
- 查看 _**Fine-tuning and Guidance（微调与引导）**_ notebook，用 🤗 Diffusers 库在新数据集上微调现有扩散模型，并用引导修改采样过程。
- 跟随 notebook 中的示例，为你的定制模型分享一个 Gradio demo。
- （可选）查看 _**Class-conditioned Diffusion Model Example（类别条件扩散模型示例）**_ notebook，了解如何为生成过程增加额外控制。
- （可选）观看[这个视频](https://www.youtube.com/watch?v=mY20iKOQ2zw)，对本单元材料做一次非正式概览。


📢 别忘了加入 [Discord](https://huggingface.co/join/discord)，在 `#diffusion-models-class` 频道讨论课程材料、分享你的作品。
 
## 微调（Fine-Tuning）

你在 Unit 1 已看到，从零训练扩散模型可能很耗时！尤其当我们推向更高分辨率时，从零训练所需的时间和数据会变得不切实际。好在有解决办法：从一个已经训练好的模型开始！这样我们起点就是一个已学会对某类图像去噪的模型，希望它比随机初始化的模型提供更好的起点。

![Example images generated with a model trained on LSUN Bedrooms and fine-tuned for 500 steps on WikiArt](https://api.wandb.ai/files/johnowhitaker/dm_finetune/2upaa341/media/images/Sample%20generations_501_d980e7fe082aec0dfc49.png)

当新数据与基础模型的原始训练数据有几分相似时，微调通常效果最好（例如，若你想生成卡通人脸，从人脸模型开始大概是个好主意），但即便领域变化相当大，收益也惊人地持续存在。上图来自[在 LSUN Bedrooms 数据集上训练的模型](https://huggingface.co/google/ddpm-bedroom-256)，在 [WikiArt 数据集](https://huggingface.co/datasets/huggan/wikiart)上微调 500 步所得。[训练脚本](https://github.com/huggingface/diffusion-models-class/blob/main/unit2/finetune_model.py)与本单元 notebook 一起提供，供参考。

## 引导（Guidance）

无条件模型对生成内容几乎不提供控制。我们可以训练一个条件模型（见下一节），它接收额外输入来引导生成过程，但若我们手上已有一个想用的、训练好的无条件模型怎么办？于是有了引导（guidance）：在生成过程的每一步，把模型预测与某个引导函数对照评估并修改，使最终生成的图像更合我们意。

![guidance example image](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/diffusion-course/guidance_eg.png)

这个引导函数几乎可以是任何东西，使这成为一项强大技术！notebook 中，我们从一个简单示例（控制颜色，如上面示例输出所示）逐步推进到一个利用名为 CLIP 的强大预训练模型、让我们能依据文本描述引导生成的示例。

## 条件化（Conditioning）

引导是从无条件扩散模型身上多榨取一些控制力的好办法，但如果在训练时就有额外信息（如类别标签或图像说明）可用，我们也可以把它喂给模型，供其预测时使用。如此一来，我们得到一个**条件**模型，推理时通过控制作为条件喂入的内容来掌控它。notebook 展示了一个类别条件模型的例子，它学会依据类别标签生成图像。

![conditioning example](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/diffusion-course/conditional_digit_generation.png)

传入这种条件信息的方式有多种，例如：
- 作为 UNet 输入的额外通道喂入。当条件信息与图像同形状时常这么做，如分割掩膜、深度图或图像的模糊版本（图像修复/超分辨率模型的情形）。它对其他类型条件也适用。例如 notebook 中，类别标签被映射为嵌入再扩展到与输入图像同宽同高，从而作为额外通道喂入。
- 创建一个嵌入，把它投影到与 UNet 一个或多个内部层输出通道数相匹配的尺寸，再加到那些输出上。时间步条件就是这么处理的，例如每个 Resnet 块的输出都会加上一个投影后的时间步嵌入。当你有 CLIP 图像嵌入这样的向量作为条件时很有用。一个著名例子是 [Stable Diffusion 的 'Image Variations' 版本](https://huggingface.co/spaces/lambdalabs/stable-diffusion-image-variations)，正是这么做的。
- 加入交叉注意力（cross-attention）层，能“关注”作为条件传入的序列。当条件是某种文本时最有用——文本先用 transformer 模型映射为嵌入序列，然后 UNet 中的交叉注意力层把这一信息融入去噪路径。Unit 3 研究 Stable Diffusion 如何处理文本条件时会看到它实战。


## 动手 Notebook

| 章节                                        | Colab                                                                                                                                                                                               | Kaggle                                                                                                                                                                                                   | Gradient                                                                                                                                                                               | Studio Lab                                                                                                                                                                                                   |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 微调与引导                                | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit2/01_finetuning_and_guidance.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit2/01_finetuning_and_guidance.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit2/01_finetuning_and_guidance.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit2/01_finetuning_and_guidance.ipynb)              |
| 类别条件扩散模型示例                               | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit2/02_class_conditioned_diffusion_model_example.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit2/02_class_conditioned_diffusion_model_example.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit2/02_class_conditioned_diffusion_model_example.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit2/02_class_conditioned_diffusion_model_example.ipynb)              |

至此，你已具备上手配套 notebook 的知识！用上面的链接在你选的平台上打开它们。微调计算量较大，若使用 Kaggle 或 Google Colab，务必把运行时类型设为 'GPU' 以获最佳效果。

主要内容在 _**微调与引导**_ 中，我们通过实例探讨这两个主题。notebook 展示如何在新数据上微调现有模型、加入引导，并把结果作为 Gradio demo 分享。配套脚本（[finetune_model.py](https://github.com/huggingface/diffusion-models-class/blob/main/unit2/finetune_model.py)）便于实验不同微调设置，还有一个[示例 Space](https://huggingface.co/spaces/johnowhitaker/color-guided-wikiart-diffusion)，可作为你在 🤗 Spaces 分享自己 demo 的模板。

在 _**类别条件扩散模型示例**_ 中，我们用 MNIST 数据集简要演示如何创建依类别标签条件的扩散模型。重点是用最简方式展示核心思想：给模型关于它应去噪什么的额外信息，我们就能在推理时控制要生成哪类图像。

## 项目时间

参照 _**微调与引导**_ notebook 中的示例，微调你自己的模型或挑一个现有模型，创建一个 Gradio demo 来展示你新掌握的引导技巧。别忘了在 Discord、Twitter 等分享你的 demo，让我们欣赏你的作品！

## 一些附加资源

[Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) —— 提出了 DDIM 采样方法（DDIMScheduler 所用）
 
[GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models](https://arxiv.org/abs/2112.10741) —— 提出了用文本对扩散模型做条件化的方法

[eDiffi: Text-to-Image Diffusion Models with an Ensemble of Expert Denoisers](https://arxiv.org/abs/2211.01324) —— 展示了如何把多种条件化方式一起使用，从而对生成样本的种类施加更多控制

发现了更多好资源？请告诉我们，我们会把它加进这份列表。
