# Unit 3：Stable Diffusion

欢迎来到 Hugging Face 扩散模型课程的 Unit 3！在本单元中，你将认识一个名为 Stable Diffusion（SD）的强大扩散模型，并探索它能做什么。

## 开始本单元 🚀

本单元的学习步骤如下：

- 请确保你已[注册本课程](https://huggingface.us17.list-manage.com/subscribe?u=7f57e683fa28b51bfc493d048&id=ef963b4162)，以便在新资料发布时收到通知。
- 阅读下面的材料，概览本单元的关键思想。
- 查看 [_**Stable Diffusion Introduction（Stable Diffusion 入门）**_ notebook](#动手-notebook)，看 SD 如何应用于一些常见用例。
- 用 [**hackathon** 文件夹](https://github.com/huggingface/diffusion-models-class/tree/main/hackathon)中的 _**Dreambooth**_ notebook 微调你自己的 Stable Diffusion 模型，并与社区分享，有机会赢取奖品和周边。
- （可选）查看 [_**Stable Diffusion Deep Dive 视频**_](https://www.youtube.com/watch?app=desktop&v=0_BBRNYInx8) 及配套 [_**notebook**_](https://github.com/fastai/diffusion-nbs/blob/master/Stable%20Diffusion%20Deep%20Dive.ipynb)，深入探讨各组件及如何为不同效果改造它们。此材料为新 FastAI 课程 ['Stable Diffusion from the Foundations'](https://www.fast.ai/posts/part2-2022.html) 而作——整门课已发布，是对本课极好的补充，适合想从零构建这类模型的人。


📢 别忘了加入 [Discord](https://huggingface.co/join/discord)，在 `#diffusion-models-class` 频道讨论课程材料、分享你的作品。

## 简介

![SD example images](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/diffusion-course/sd_demo_images.jpg)<br>
_用 Stable Diffusion 生成的示例图像_

Stable Diffusion 是一个强大的文本条件潜在扩散模型。别担心，这些词我们很快解释！它能根据文本描述创造惊艳图像，在互联网上引发轰动。本单元中，我们将探索 SD 如何工作，以及它还能玩出什么花样。
 
## 潜在扩散（Latent Diffusion）

随着图像尺寸增长，处理这些图像所需的算力也随之增长。这在一个叫自注意力（self-attention）的操作中尤为明显，其运算量随输入数量呈平方增长。一张 128px 方形图是 64px 方形图像素的 4 倍，所以在自注意力层中需 16 倍（即 4<sup>2</sup>）的显存和计算。这对想生成高分辨率图像的人来说是个难题！

![latent diffusion diagram](https://github.com/CompVis/latent-diffusion/raw/main/assets/modelfigure.png)<br>
_图来自 [Latent Diffusion 论文](http://arxiv.org/abs/2112.10752)_

潜在扩散用一个名为变分自编码器（VAE）的独立模型把图像**压缩**到更小空间维度，从而缓解此问题。其依据是图像往往含大量冗余信息——给定足够训练数据，VAE 有望学会为输入图像生成一个更小的表示，再基于这个小的**潜在（latent）**表示以高保真度重建图像。SD 中的 VAE 接收 3 通道图像，产出 4 通道潜在表示，每个空间维度缩 8 倍。也就是说，一张 512px 方形输入图会被压缩成 4×64×64 的潜在表示。

通过在这些**潜在表示**而非全分辨率图像上施加扩散过程，我们能获得使用更小图像的诸多好处（更低显存、UNet 所需层更少、生成更快……），且一旦准备好查看最终结果，仍可把结果解码回高分辨率图像。这一创新大幅降低了训练和运行这些模型的成本。 

## 文本条件化

Unit 2 中我们展示了把额外信息喂给 UNet 如何让我们对生成图像的类型施加一些额外控制。这叫条件化。给定图像的加噪版本，模型任务是依据**额外线索**（如类别标签，或在 Stable Diffusion 中是图像的文本描述）预测去噪版本。推理时，我们喂入想看的图像描述和一些纯噪声作为起点，模型尽力把随机输入“去噪”成与说明匹配的东西。 

![text encoder diagram](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/diffusion-course/text_encoder_noborder.png)<br>
_展示文本编码过程的图：把输入 prompt 转为一组文本嵌入（encoder_hidden_states），再作为条件喂给 UNet。_

为此，我们需要为文本创建一个能捕捉其描述相关信息的数值表示。SD 借助一个基于 CLIP 的预训练 transformer 模型。CLIP 的文本编码器当初为把图像说明处理成可比较图文的形式而设计，所以很适合从图像描述生成有用表示。输入 prompt 先被分词（基于一个大词表，每个词或子词分配一个特定 token），再送入 CLIP 文本编码器，为每个 token 产出一个 768 维（SD 1.X）或 1024 维（SD 2.X）向量。为保持一致，prompt 总被填充/截断到 77 个 token 长，所以我们用作条件的最终表示是每条 prompt 一个 77×1024 形状的张量。

![conditioning diagram](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/diffusion-course/sd_unet_color.png)

那么，我们究竟如何把这条件信息喂给 UNet 供其预测时使用？答案是交叉注意力（cross-attention）。UNet 中散布着交叉注意力层。UNet 中每个空间位置都能“关注”文本条件中的不同 token，把 prompt 的相关信息引入。上图展示这文本条件（以及基于时间步的条件）如何在不同位置喂入。如你所见，UNet 在每一层都有充分机会利用这一条件！

## 无分类器引导（Classifier-free Guidance）

事实证明，即便已费尽心思让文本条件尽量有用，模型在预测时仍倾向于主要依赖加噪输入图像而非 prompt。这某种程度上也说得通——许多说明与对应图像只有松散关联，于是模型学会不太依赖描述！但生成新图像时这就麻烦了——若模型不遵循 prompt，我们可能得到与描述毫不相干的图像。

![CFG scale demo grid](https://huggingface.co/datasets/huggingface-course/documentation-images/resolve/main/diffusion-course/cfg_example_0_1_2_10.jpeg)<br>
_prompt "An oil painting of a collie in a top hat"（戴礼帽柯利犬的油画）在 CFG scale 0、1、2、10（从左到右）下生成的图像_

为解决此问题，我们用一个叫无分类器引导（Classifier-Free Guidance, CFG）的技巧。训练时，文本条件有时留空，迫使模型学会在无文本信息下去噪图像（无条件生成）。然后推理时，我们做两次独立预测：一次以文本 prompt 为条件，一次不带。接着用这两次预测之差，按某个缩放因子（引导尺度 guidance scale）创建一个最终合成预测，使其在文本条件预测所指方向上推得**更远**，希望得到更贴合 prompt 的图像。上图展示同一 prompt 在不同引导尺度下的输出——如你所见，值越高，图像越贴合描述。

## 其他类型条件化：超分辨率、图像修复与深度到图像

可以创建接收额外类型条件的 Stable Diffusion 变体。例如，[Depth-to-Image 模型](https://huggingface.co/stabilityai/stable-diffusion-2-depth)有额外输入通道接收关于被去噪图像的深度信息，推理时我们可喂入目标图像的深度图（用单独模型估计），希望生成整体结构相似的图像。 

![depth to image example](https://huggingface.co/stabilityai/stable-diffusion-2-depth/resolve/main/depth2image.png)<br>
_深度条件 SD 能生成整体结构相同的不同图像（示例来自 StabilityAI）_

类似地，我们可以喂入低分辨率图像作为条件，让模型生成高分辨率版本（[Stable Diffusion Upscaler 所用](https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler)）。最后，我们可喂入一张掩膜标出图像中需重新生成的区域，作为“图像修复（in-painting）”任务的一部分，非掩膜区域需保持原样，掩膜区域生成新内容。 

## 用 DreamBooth 微调

![dreambooth diagram](https://dreambooth.github.io/DreamBooth_files/teaser_static.jpg)
_图来自 [dreambooth 项目页](https://dreambooth.github.io/)，基于 Imagen 模型_

DreamBooth 是一种微调文本到图像模型、给它“教”一个新概念（如特定物体或风格）的技术。该技术最初为 Google 的 Imagen 模型开发，但很快被[改用于 stable diffusion](https://huggingface.co/docs/diffusers/training/dreambooth)。效果可以极为惊艳（若你最近在社交媒体上见过谁的 AI 头像，多半来自 dreambooth 类服务），但该技术对所用设置也很敏感，所以看看我们的 notebook 和[这篇对不同训练参数的出色调查](https://huggingface.co/blog/dreambooth)，了解如何让它尽可能好用。

## 动手 Notebook

| 章节                                        | Colab                                                                                                                                                                                               | Kaggle                                                                                                                                                                                                   | Gradient                                                                                                                                                                               | Studio Lab                                                                                                                                                                                                   |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Stable Diffusion 入门                                | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit3/01_stable_diffusion_introduction.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit3/01_stable_diffusion_introduction.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit3/01_stable_diffusion_introduction.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit3/01_stable_diffusion_introduction.ipynb)              |
| DreamBooth 黑客松 Notebook                      | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/hackathon/dreambooth.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/hackathon/dreambooth.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/hackathon/dreambooth.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/hackathon/dreambooth.ipynb)              |
| Stable Diffusion 深入                               | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fastai/diffusion-nbs/blob/master/Stable%20Diffusion%20Deep%20Dive.ipynb )              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/fastai/diffusion-nbs/blob/master/Stable%20Diffusion%20Deep%20Dive.ipynb )              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/fastai/diffusion-nbs/blob/master/Stable%20Diffusion%20Deep%20Dive.ipynb )              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/fastai/diffusion-nbs/blob/master/Stable%20Diffusion%20Deep%20Dive.ipynb )              |

至此，你已具备上手配套 notebook 的知识！用上面的链接在你选的平台上打开它们。DreamBooth 需要大量算力，若使用 Kaggle 或 Google Colab，务必把运行时类型设为 'GPU' 以获最佳效果。 

'Stable Diffusion 入门' notebook 是用 🤗 Diffusers 库对 stable diffusion 的简短介绍，通过 pipeline 走一些基本的生成与修改图像的用法示例。

在 DreamBooth 黑客松 Notebook（位于 [hackathon 文件夹](https://github.com/huggingface/diffusion-models-class/tree/main/hackathon)）中，我们展示如何在你自己的图像上微调 SD，创建覆盖新风格或概念的定制模型版本。

最后，'Stable Diffusion 深入' notebook 与视频拆解了一条典型生成 pipeline 的每一步，并建议一些新颖方式来修改各阶段以获得额外创作控制。 


## 项目时间

按 **DreamBooth** notebook 中的指引，为指定类别之一训练你自己的模型。务必在提交中包含示例输出，以便我们选出各类别中最佳模型！详见 [hackathon 信息](https://github.com/huggingface/diffusion-models-class/tree/main/hackathon)，了解奖品、GPU 额度等。

## 一些附加资源

- [High-Resolution Image Synthesis with Latent Diffusion Models](http://arxiv.org/abs/2112.10752) —— 提出 Stable Diffusion 背后方法的论文。

- [CLIP](https://openai.com/blog/clip/) —— CLIP 学会连接文本与图像，CLIP 文本编码器用于把文本 prompt 转为 SD 所用的丰富数值表示。另见[这篇关于 OpenCLIP 的文章](https://wandb.ai/johnowhitaker/openclip-benchmarking/reports/Exploring-OpenCLIP--VmlldzoyOTIzNzIz)，了解近期开源 CLIP 变体背景（其中之一用于 SD 版本 2）。

- [GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models](https://arxiv.org/abs/2112.10741) —— 一篇演示文本条件化与 CFG 的早期论文。

发现了更多好资源？请告诉我们，我们会把它加进这份列表。
