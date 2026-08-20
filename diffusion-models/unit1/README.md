# Unit 1：扩散模型入门

欢迎来到 Hugging Face 扩散模型课程的 Unit 1！在本单元中，你将学习扩散模型的基本工作原理，并学会使用 🤗 Diffusers 库创建自己的扩散模型。

## 开始本单元 🚀

本单元的学习步骤如下：

- 请确保你已[注册本课程](https://huggingface.us17.list-manage.com/subscribe?u=7f57e683fa28b51bfc493d048&id=ef963b4162)，以便在新资料发布时收到通知。
- 阅读下面的入门材料，以及任何你感兴趣的附加资源。
- 查看下方的 _**Introduction to Diffusers（Diffusers 入门）**_ notebook，用 🤗 Diffusers 库把理论付诸实践。
- 使用该 notebook 或所链接的训练脚本，训练并分享你自己的扩散模型。
- （可选）如果你对“从零实现最简版本”并探讨其中各种设计决策感兴趣，可深入阅读 _**Diffusion Models from Scratch（从零搭建扩散模型）**_ notebook。
- （可选）观看[这个视频](https://www.youtube.com/watch?v=09o5cv6u76c)，对本单元材料做一次非正式的概览。


📢 别忘了加入 [Discord](https://huggingface.co/join/discord)，在 `#diffusion-models-class` 频道讨论课程材料、分享你的作品。
 
## 什么是扩散模型？

扩散模型是“生成模型”这类算法中相对较新的成员。生成建模的目标是：给定若干训练样本，学会**生成**数据（如图像或音频）。一个好的生成模型应能产生一组**多样**的、与训练数据相似却又非精确复制的输出。扩散模型如何做到这一点？为便于说明，我们以图像生成为例。

<p align="center">
    <img src="https://user-images.githubusercontent.com/10695622/174349667-04e9e485-793b-429a-affe-096e8199ad5b.png" width="800"/>
    <br>
    <em> 图片来自 DDPM 论文 (https://arxiv.org/abs/2006.11239)。</em>
<p>

扩散模型成功的秘诀在于扩散过程的迭代本质。生成从随机噪声开始，经过若干步骤逐步精炼，直到输出图像浮现。在每一步，模型估计如何从当前输入走向完全去噪的版本。但由于每步只做微小改动，早期阶段（此时预测最终输出极困难）的估计误差可在后续更新中被纠正。

与其他一些生成模型相比，扩散模型的训练相对简单。我们反复执行：
1) 从训练数据加载一些图像
2) 加入不同强度的噪声。记住，我们希望模型无论面对极噪图像还是接近完美的图像，都能很好地估计如何“修复”（去噪）。
3) 把加噪后的输入送入模型
4) 评估模型去噪这些输入的表现
5) 用这些信息更新模型权重

用训练好的模型生成新图像时，我们从一个完全随机的输入出发，反复送入模型，每次依据模型预测做少量更新。后面会看到，有许多采样方法试图精简这一过程，让我们以尽可能少的步数生成优质图像。

我们会在 Unit 1 的动手 notebook 中详细展示上述每一步。在 Unit 2，我们会看如何通过额外条件（如类别标签）或引导（guidance）等技术，修改该过程以对模型输出施加更多控制。Unit 3 和 Unit 4 将探索一个极为强大的扩散模型——Stable Diffusion，它能根据文本描述生成图像。  

## 动手 Notebook

至此，你已具备上手配套 notebook 的知识！这里两份 notebook 从不同角度切入同一思想。
 
| 章节                                        | Colab                                                                                                                                                                                               | Kaggle                                                                                                                                                                                                   | Gradient                                                                                                                                                                               | Studio Lab                                                                                                                                                                                                   |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Diffusers 入门                                | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit1/01_introduction_to_diffusers.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit1/01_introduction_to_diffusers.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit1/01_introduction_to_diffusers.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit1/01_introduction_to_diffusers.ipynb)              |
| 从零搭建扩散模型                                | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/huggingface/diffusion-models-class/blob/main/unit1/02_diffusion_models_from_scratch.ipynb)              | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/huggingface/diffusion-models-class/blob/main/unit1/02_diffusion_models_from_scratch.ipynb)              | [![Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/huggingface/diffusion-models-class/blob/main/unit1/02_diffusion_models_from_scratch.ipynb)              | [![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/huggingface/diffusion-models-class/blob/main/unit1/02_diffusion_models_from_scratch.ipynb)              |

在 _**Diffusers 入门**_ 中，我们用 diffusers 库的构建块展示上述各步骤。你很快会看到如何在自己选择的任意数据上创建、训练并采样扩散模型。到 notebook 结尾，你将能读懂并修改示例训练脚本，训练扩散模型并与世界分享！该 notebook 还引出本单元的主要练习：我们将集体尝试找出不同规模下扩散模型的好“训练配方”——更多信息见下一节。

在 _**从零搭建扩散模型**_ 中，我们用 PyTorch 从零、尽可能简单地实现这些同样步骤（给数据加噪、创建模型、训练与采样），再把这个“玩具示例”与 diffusers 版本对比，指出两者差异及改进之处。目标是让你熟悉不同组件及其背后的设计决策，从而在看到新实现时能迅速识别关键思想。

## 项目时间

既然基础已掌握，那就试着训练一个或多个扩散模型吧！_**Diffusers 入门**_ notebook 结尾给出了一些建议。务必把你的结果、训练配方与发现分享给社区，以便大家共同找出训练这些模型的最佳方式。

## 一些附加资源
 
[The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) 是对 DDPM 代码与理论的深度讲解，用数学和代码展示了所有不同组件，并链接了若干论文供进一步阅读。
 
Hugging Face 关于[无条件图像生成（Unconditional Image-Generation）](https://huggingface.co/docs/diffusers/training/unconditional_training)的文档，给出了如何用官方训练示例脚本训练扩散模型的若干例子，含创建自己数据集的代码。

AI Coffee Break 关于扩散模型的视频：https://www.youtube.com/watch?v=344w5h24-h8

Yannic Kilcher 关于 DDPM 的视频：https://www.youtube.com/watch?v=W-O7AZNzbzQ

发现了更多好资源？请告诉我们，我们会把它加进这份列表。
