# Unit 4：扩散模型的进一步探索

欢迎来到 Hugging Face 扩散模型课程的 Unit 4！在本单元中，我们将看看最新研究中涌现的众多对扩散模型的改进与扩展。本单元代码量比之前单元少，旨在为你提供进一步研究的跳板。

## 开始本单元 🚀

本单元的学习步骤如下：

- 请确保你已[注册本课程](https://huggingface.us17.list-manage.com/subscribe?u=7f57e683fa28b51bfc493d048&id=ef963b4162)，以便在课程加入新单元时收到通知。
- 阅读下面的材料，概览本单元涵盖的不同主题。
- 通过链接的视频与资源深入任意特定主题。
- 探索示例 notebook，然后阅读 '下一步去哪' 一节获取项目建议。

📢 别忘了加入 [Discord](https://huggingface.co/join/discord)，在 `#diffusion-models-class` 频道讨论课程材料、分享你的作品。

## 目录

- [Unit 4：扩散模型的进一步探索](#unit-4扩散模型的进一步探索)
  - [开始本单元 🚀](#开始本单元-rocket)
  - [目录](#目录)
  - [通过蒸馏实现更快采样](#通过蒸馏实现更快采样)
  - [训练改进](#训练改进)
  - [生成与编辑的更多控制](#生成与编辑的更多控制)
  - [视频](#视频)
  - [音频](#音频)
  - [新架构与方法——迈向“迭代精炼”](#新架构与方法迈向迭代精炼)
  - [动手 Notebook](#动手-notebook)
  - [下一步去哪？](#下一步去哪)


## 通过蒸馏实现更快采样

渐进蒸馏（progressive distillation）是这样一种技术：取一个现有扩散模型，用它训练一个推理所需步数更少的新版本。'学生'模型从'教师'模型的权重初始化。训练时，教师模型执行两步采样，学生模型试图在单步内匹配所得预测。该过程可多次重复，上一轮的学生模型成为下一阶段的教师。最终得到一个能以比原教师模型少得多步数（通常 4 或 8 步）产出不错样本的模型。核心机制见[提出该思想的论文](http://arxiv.org/abs/2202.00512)中的下图：

![image](https://user-images.githubusercontent.com/6575163/211016659-7dac24a5-37e2-45f9-aba8-0c573937e7fb.png)

_渐进蒸馏示意（来自[论文](http://arxiv.org/abs/2202.00512)）_

用现有模型“教”新模型的思想可被扩展，创建引导模型：教师模型使用无分类器引导技术，学生模型须学会基于一个指定目标引导尺度的额外输入，在单步内产出等价输出。这进一步减少了产出高质量样本所需的模型评估次数。[这个视频](https://www.youtube.com/watch?v=ZXuK6IRJlnk)概览了该方法。

注：Stable Diffusion 的蒸馏版本可在[此处](https://huggingface.co/docs/diffusers/main/en/using-diffusers/distilled_sd)使用。

关键参考：
- [Progressive Distillation For Fast Sampling Of Diffusion Models](http://arxiv.org/abs/2202.00512)
- [On Distillation Of Guided Diffusion Models](http://arxiv.org/abs/2210.03142)

## 训练改进

已有若干额外技巧被开发出来改进扩散模型训练。本节我们力图捕捉近期论文的核心思想。持续有新研究带来更多改进，所以若你看到觉得应加进来的论文，请告诉我们！

![image](https://user-images.githubusercontent.com/6575163/211021220-e87ca296-cf15-4262-9359-7aeffeecbaae.png)
_[ERNIE-ViLG 2.0 论文](http://arxiv.org/abs/2210.15257)的图 2_

关键训练改进：
- 调优噪声调度、损失加权和采样轨迹以提升训练效率。Karras 等人的 [Elucidating the Design Space of Diffusion-Based Generative Models](http://arxiv.org/abs/2206.00364) 是探讨其中一些设计选择的出色论文。
- 在多样长宽比上训练，如[课程启动活动的这个视频](https://www.youtube.com/watch?v=g6tIUrMvOec)所述。
- 级联扩散模型，先在低分辨率训练一个模型，再训练一个或多个超分模型。用于 DALLE-2、Imagen 等做高分辨率图像生成。
- 更好的条件化，融入富文本嵌入（[Imagen](https://arxiv.org/abs/2205.11487) 用了一个叫 T5 的大语言模型）或多种条件类型（[eDiffi](http://arxiv.org/abs/2211.01324)）。
- “知识增强”——把预训练图像描述和目标检测模型融入训练过程，生成信息量更大的描述并取得更好性能（[ERNIE-ViLG 2.0](http://arxiv.org/abs/2210.15257)）。
- “去噪专家混合”（MoDE）——为不同噪声水平训练不同模型变体（'专家'），如上图来自 [ERNIE-ViLG 2.0 论文](http://arxiv.org/abs/2210.15257)所示。

关键参考：
- [Elucidating the Design Space of Diffusion-Based Generative Models](http://arxiv.org/abs/2206.00364)
- [eDiffi: Text-to-Image Diffusion Models with an Ensemble of Expert Denoisers](http://arxiv.org/abs/2211.01324)
- [ERNIE-ViLG 2.0: Improving Text-to-Image Diffusion Model with Knowledge-Enhanced Mixture-of-Denoising-Experts](http://arxiv.org/abs/2210.15257)
- [Imagen - Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding](https://arxiv.org/abs/2205.11487)（[demo 站点](https://imagen.research.google/)）

## 生成与编辑的更多控制

除训练改进外，采样与推理阶段也有若干创新，包括许多能为现有扩散模型增加新能力的方法。

![image](https://user-images.githubusercontent.com/6575163/212529129-3de41cf4-6f70-4607-8448-e9bbe9d190cf.png)
_'paint-with-words'（[eDiffi](http://arxiv.org/abs/2211.01324)）生成的样本_

视频 ['Editing Images with Diffusion Models'](https://www.youtube.com/watch?v=zcG7tG3xS3s) 概览了用扩散模型编辑现有图像的不同方法。可用技术大致分四类：

1) 加噪后再用新 prompt 去噪。这是 `img2img` pipeline 背后的思想，在多篇论文中被修改与扩展：
- [SDEdit](https://sde-image-editing.github.io/) 与 [MagicMix](https://magicmix.github.io/) 基于此思想。
- DDIM 反转（教程链接待补）用模型“反转”采样轨迹而非加随机噪声，提供更多控制。
- [Null-text Inversion](https://null-text-inversion.github.io/) 通过优化每步用于无分类器引导的无条件文本嵌入，大幅提升这类方法的效果，实现极高质量的基于文本的图像编辑。
2) 扩展 (1) 的思想但用掩膜控制效果施加位置：
- [Blended Diffusion](https://omriavrahami.com/blended-diffusion-page/) 提出基本思想。
- [此 demo](https://huggingface.co/spaces/nielsr/text-based-inpainting) 用现有分割模型（CLIPSeg）基于文本描述创建掩膜。
- [DiffEdit](https://arxiv.org/abs/2210.11427) 是一篇出色论文，展示如何用扩散模型本身基于文本生成合适的编辑掩膜。
- [SmartBrush: Text and Shape Guided Object Inpainting with Diffusion Model](https://arxiv.org/abs/2212.05034) 微调扩散模型以实现更准确的掩膜引导修复。
3) 交叉注意力控制：用扩散模型中的交叉注意力机制控制编辑的空间位置，实现更细粒度控制：
- [Prompt-to-Prompt Image Editing with Cross Attention Control](https://arxiv.org/abs/2208.01626) 是提出该思想的关键论文，该技术[后被应用于 Stable Diffusion](https://wandb.ai/wandb/cross-attention-control/reports/Improving-Generative-Images-with-Instructions-Prompt-to-Prompt-Image-Editing-with-Cross-Attention-Control--VmlldzoyNjk2MDAy)。
- 该思想也用于 'paint-with-words'（[eDiffi](http://arxiv.org/abs/2211.01324)，如上所示）。
4) 在单张图像上微调（“过拟合”），再用微调后的模型生成。以下两篇论文大致同时发表了该思想的变体：
- [Imagic: Text-Based Real Image Editing with Diffusion Models](https://arxiv.org/abs/2210.09276)。
- [UniTune: Text-Driven Image Editing by Fine Tuning an Image Generation Model on a Single Image
](https://arxiv.org/abs/2210.09477)。

论文 [InstructPix2Pix: Learning to Follow Image Editing Instructions](https://arxiv.org/abs/2211.09800) 值得注意：它用上述一些图像编辑技术构建了一个图像对合成数据集，配以图像编辑指令（用 GPT3.5 生成），训练出一个能基于自然语言指令编辑图像的新模型。


## 视频

![image](https://user-images.githubusercontent.com/6575163/213657523-be40178a-4357-410b-89e3-a4cbd8528900.png)
_[用 Imagen Video 生成的示例视频](https://imagen.research.google/video/)的静帧_

视频可表示为图像序列，扩散模型的核心思想可应用于这些序列。近期工作聚焦于寻找合适架构（如作用于整序列的 '3D UNet'）以及高效处理视频数据。由于高帧率视频比静态图像涉及多得多数据，当前方法倾向于先生成低分辨率、低帧率视频，再施加空间与时间超分辨率，产出最终高质量视频输出。

关键参考：
- [Video Diffusion Models](https://video-diffusion.github.io/)
- [IMAGEN VIDEO: HIGH DEFINITION VIDEO GENERATION WITH DIFFUSION MODELS](https://imagen.research.google/video/paper.pdf)

## 音频

![image](https://user-images.githubusercontent.com/6575163/213657272-a1b54017-216f-453b-9b28-97c6fef21f54.png)

_用 Riffusion 生成的频谱图（[图片来源](https://www.riffusion.com/about)）_

虽有一些直接用扩散模型生成音频的工作（如 [DiffWave](https://arxiv.org/abs/2009.09761)），但迄今最成功的方法是把音频信号转为叫频谱图（spectrogram）的东西，它实质上把音频“编码”成一张 2D“图像”，然后用我们惯用于图像生成的扩散模型来训练。生成的频谱图再用现有方法转回音频。这一思路是近期发布的 Riffusion 背后的方法——它微调 Stable Diffusion 生成以文本为条件的频谱图——[在此试用](https://www.riffusion.com/)。

音频生成领域发展极快。截至撰写时，过去一周至少有 5 项新进展公布，在下表中以星号标出：

关键参考：
- [DiffWave: A Versatile Diffusion Model for Audio Synthesis](https://arxiv.org/abs/2009.09761)
- ['Riffusion'](https://www.riffusion.com/about)（及[代码](https://github.com/riffusion/riffusion)）
- *[MusicLM](https://google-research.github.io/seanet/musiclm/examples/) 由 Google 开发，能从文本生成连贯音频，并可由哼唱或口哨旋律做条件。
- *[RAVE2](https://github.com/acids-ircam/RAVE) —— 变分自编码器的新版本，将用于音频任务的潜在扩散。这被用于即将公布的 *[AudioLDM](https://twitter.com/LiuHaohe/status/1619119637660327936?s=20&t=jMkPWBFuAH19HI9m5Sklmg) 模型。
- *[Noise2Music](https://noise2music.github.io/) —— 训练用于基于文本描述生成高质量 30 秒音频片段的扩散模型。
- *[Make-An-Audio: Text-To-Audio Generation with Prompt-Enhanced Diffusion Models](https://text-to-audio.github.io/) —— 训练用于基于文本生成多样声音的扩散模型。
- *[Moûsai: Text-to-Music Generation with Long-Context Latent Diffusion](https://arxiv.org/abs/2301.11757)

## 新架构与方法——迈向“迭代精炼”

![image](https://user-images.githubusercontent.com/6575163/213731066-0fbe38a7-233f-42be-99fc-38cea889c86b.png)

_[Cold Diffusion](http://arxiv.org/abs/2208.09392) 论文的图 1_

我们正慢慢走出“扩散”模型的原始狭义定义，迈向一类更通用的、执行**迭代精炼**的模型：某种形式的损坏（如前向扩散中加高斯噪声）被逐步反转以生成样本。'Cold Diffusion' 论文证明许多其他类型的损坏也能被迭代“撤销”以生成图像（示例见上图），近期基于 transformer 的方法也证明了 token 替换或掩蔽作为去噪策略的有效性。

![image](https://user-images.githubusercontent.com/6575163/213731351-7fd6c98c-6ba6-4bd9-a898-230002fc334f.png)

_[MaskGIT](http://arxiv.org/abs/2202.04200) 的 pipeline_

许多当前扩散模型核心的 UNet 架构也正被不同替代方案取代，最显著的是各种基于 transformer 的架构。[Scalable Diffusion Models with Transformers (DiT)](https://www.wpeebles.com/DiT) 用 transformer 取代 UNet 做一个相当标准的扩散模型方法，效果出色。[Recurrent Interface Networks](https://arxiv.org/pdf/2212.11972.pdf) 应用一种新颖的基于 transformer 的架构和训练策略以追求额外效率。[MaskGIT](http://arxiv.org/abs/2202.04200) 与 [MUSE](http://arxiv.org/abs/2301.00704) 用 transformer 模型处理图像的分词化表示，尽管 [Paella](https://arxiv.org/abs/2211.07292v1) 模型证明 UNet 也能成功用于这些基于 token 的范式。

每篇新论文都在开发更高效的方法，在这些迭代精炼任务上达到峰值性能的样子可能还需一些时日才会显现。还有太多有待探索！

关键参考

- [Cold Diffusion: Inverting Arbitrary Image Transforms Without Noise](http://arxiv.org/abs/2208.09392)
- [Scalable Diffusion Models with Transformers (DiT)](https://www.wpeebles.com/DiT)
- [MaskGIT: Masked Generative Image Transformer](http://arxiv.org/abs/2202.04200)
- [Muse: Text-To-Image Generation via Masked Generative Transformers](http://arxiv.org/abs/2301.00704)
- [Fast Text-Conditional Discrete Denoising on Vector-Quantized Latent Spaces (Paella)](https://arxiv.org/abs/2211.07292v1)
- [Recurrent Interface Networks](https://arxiv.org/pdf/2212.11972.pdf) —— 一种有前景的新架构，不依赖潜在扩散或超分辨率就能很好生成高分辨率图像。另见 [simple diffusion: End-to-end diffusion for high-resolution images](https://arxiv.org/abs/2301.11093)，强调噪声调度对更高分辨率训练的重要性。

## 动手 Notebook

| 章节                                        | Colab                                                                                                                                                                                               | Kaggle                                                                                                                                                                                                   | Gradient                                                                                                                                                                               | Studio Lab                                                                                                                                                                                                   |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DDIM 反转                                | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit4/01_ddim_inversion.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit4/01_ddim_inversion.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit4/01_ddim_inversion.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit4/01_ddim_inversion.ipynb)              |
| 音频扩散                                | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit4/02_diffusion_for_audio.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit4/02_diffusion_for_audio.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit4/02_diffusion_for_audio.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit4/02_diffusion_for_audio.ipynb)              |

本单元涵盖了大量不同思想，其中许多值得未来做更详尽的后续课程。目前，你可以通过我们准备的动手 notebook 从众多主题中选两个。
- **DDIM 反转**展示一种叫反转（inversion）的技术如何用于以现有扩散模型编辑图像。
- **音频扩散**介绍频谱图思想，并展示在特定音乐流派上微调音频扩散模型的最小示例。

## 下一步去哪？

这是本课程目前的最后一个单元，意味着下一步由你决定！记住，你随时可在 Hugging Face [Discord](https://huggingface.co/join/discord) 提问并聊你的项目。我们期待看到你的创作 🤗。
