# SME-YOLO：一种用于PCB表面微小缺陷检测的实时检测器

孟涵

国际技术学院

河南大学

中国河南郑州

2124030172@henu.edu.cn

2026年1月19日

# 摘要

印刷电路板（PCB）表面缺陷直接威胁产品的可靠性和安全性。然而，由于PCB缺陷通常具有尺寸微小、纹理相似性高、尺度分布不均匀等特点，实现高精度检测面临巨大挑战。为解决这些挑战，本文提出了一种基于YOLOv11n的新型框架，命名为SME-YOLO（Small-target Multi-scale Enhanced YOLO）。首先，我们采用了归一化Wasserstein距离损失（NWDLoss）。该指标有效缓解了交并比（IoU）对微小目标位置偏差的敏感性。其次，用高效上采样卷积块（EUCB）替代了原始上采样模块。通过利用多尺度卷积，EUCB逐步恢复空间分辨率，增强微小缺陷的边缘和纹理细节保留。最后，本文提出了多尺度聚焦注意力（MSFA）模块。该模块针对PCB缺陷的特殊空间分布而设计，自适应增强关键尺度区间的感知，实现局部细粒度特征与全局上下文信息的高效融合。在PKU-PCB数据集上的实验结果表明，SME-YOLO达到了最先进的性能。具体而言，与基线模型YOLOv11n相比，SME-YOLO将mAP提高了2.2%，精确率提高了4%，验证了所提方法的有效性。

# 1 引言

印刷电路板（PCB）作为电子设备的核心载体，在产品可靠性和安全性方面起着关键作用。PCB表面缺陷直接威胁整个系统的功能。在交通运输、航空航天、医疗保健等高敏感领域，由PCB缺陷引起的电气异常可能导致系统故障，甚至造成服务中断、经济损失或人员伤亡。从经济角度看，出厂前漏检的缺陷通常会引发大规模产品召回，造成巨大的间接损害。随着全球电气化和信息化水平的不断提高，PCB需求呈现长期增长趋势。因此，开发高效准确的PCB表面缺陷检测方法具有重要的理论价值和实际意义。

早期PCB缺陷检测依赖于人工目视检查。这种方法不仅成本高、效率低，而且容易受到主观性、环境条件等因素的影响，容易产生视觉疲劳。因此，人工检测难以满足电子制造业的精度和效率需求。随着计算机视觉的快速发展，基于深度学习的目标检测技术以其低成本、高效率、自动化的优势逐渐取代了人工检测。其中，YOLO（You Only Look Once）系列因其出色的检测速度与精度平衡，成为工业检测的主流选择。

尽管YOLO模型在通用目标检测任务中表现出色，但将其直接应用于PCB表面缺陷检测仍面临诸多挑战：（1）微小目标检测困难：PCB表面大多数缺陷相对于整块板子来说空间尺寸极小，在高分辨率图像中通常仅占0.1%的面积。这些特征在下采样和特征融合过程中容易丢失。（2）局部纹理高度相似：PCB的局部结构高度重复，使模型难以区分正常结构与缺陷。（3）多尺度分布不均匀：不同类型的缺陷（如针孔、划痕、块状污染）在空间尺度上存在显著的不均匀性，要求检测器具备更强的多尺度适应性。

现有针对PCB缺陷检测的YOLO改进方案在特征增强、注意力机制和多尺度融合方面进行了优化。然而，这些方法存在共同的局限性：（1）基于IoU的损失函数敏感：这些函数对微小目标的位置偏差高度敏感，导致微小缺陷的定位精度不足。（2）通用上采样的局限：标准上采样方法在恢复空间分辨率时，对细粒度纹理的表达能力有限，往往会模糊或稀释微小目标的边界信息。（3）注意力机制缺乏针对性优化：当前的注意力机制并未针对PCB缺陷的特定尺度分布进行优化。虽然提高了多尺度适应性，但在非关键尺度上浪费了算力，在关键的微小尺度上未能提取足够的特征。

针对这些问题，本文基于YOLOv11n架构提出了一种轻量化高精度检测模型SME-YOLO（Small-target Multi-scale Enhanced YOLO）。主要贡献如下：

1）引入归一化Wasserstein距离损失（NWDLoss）。将边界框损失函数替换为NWDLoss。将边界框建模为二维高斯分布，利用归一化Wasserstein距离来衡量预测框与真实框之间的相似性。这种方法有效缓解了IoU对微小目标位置偏差的敏感性，提高了定位精度。

2）使用EUCB优化上采样。用高效上采样卷积块（EUCB）替代原始上采样模块。通过采用多尺度卷积，EUCB逐步恢复特征图的空间分辨率，增强微小目标的边缘和纹理细节保留。

3）使用MSFA增强多尺度特征提取。多尺度聚焦注意力（MSFA）模块替代骨干网络中的C3k2结构。该模块根据PCB缺陷的尺度分布特征重构卷积核配置，利用双同尺度分支进行隐式集成，并移除冗余的大核以降低计算开销，实现了多尺度感知与计算效率的有效平衡。

在北京大学智能机器人开放实验室整理的PKU-Market-PCB数据集上的实验表明，所提方法以较少的参数量达到了97.0%的mAP，比基线YOLOv11n提高了2.2%，验证了所提改进的有效性。

# 2 相关工作

# 2.1 PCB表面缺陷检测方法概述

PCB表面缺陷检测技术经历了从传统图像处理到机器学习，再到深度学习的发展历程。早期的检测方法主要依赖传统图像处理技术，包括模板匹配、阈值分割和边缘检测。Hassanin等人提出了基于SURF特征的自动化PCB检测方法。通过构建器件特征描述符字典，结合图像配准、滤波、分割和形态学操作，实现了元器件缺失的精确定位和识别。Chang等人提出了一种基于PSO优化阈值分割和SURF特征的PCB缺陷检测方法。该方法利用粒子群优化（PSO）改进Otsu分割算法，并结合SURF与FLANN进行特征匹配，进一步提高了检测精度。虽然这些传统算法简单快速，但对光照变化和环境噪声敏感，鲁棒性较差。此外，它们需要人工调整大量参数，难以适应复杂多样的缺陷形态。随着计算机技术的发展，机器学习方法逐渐取代了传统图像处理。机器学习方法能够从训练数据中自动学习缺陷判别规则和特征模式，更有效地处理光照变化和环境噪声，无需人工参数调优。

机器学习方法主要分为传统机器学习（手工特征+分类器）和深度学习。传统机器学习包括支持向量机（SVM）、随机森林和AdaBoost。Zhang等人提出了一种基于随机森林的表面贴装器件缺陷检测算法。通过从子区域提取形状、灰度和纹理特征进行分类，显著提高了检测速度。Yao等人开发了一种基于局部图像块自监督学习的PCB缺陷检测技术（SLLIP）。该方法利用图像块的相对位置估计、空间邻域相似性和k-means聚类来学习语义特征，通过特征差异检测异常，取得了优异的性能。然而，传统机器学习方法严重依赖手工特征，无法自主学习PCB缺陷的特征表示。面对复杂多变的缺陷特征，手工特征不仅设计耗时，而且表达能力和泛化能力有限。因此，能够自主学习特征表示的深度学习方法成为更广泛的选择。

深度学习方法主要分为两阶段和一阶段两种架构。两阶段方法采用"候选区域-精细分类"策略，首先生成可能包含缺陷的候选区域，然后对这些区域进行分类和边界回归。代表性算法包括R-CNN系列（R-CNN、Fast R-CNN、Faster R-CNN）和Mask R-CNN。Liu等人提出了一种基于Swin Transformer的缺陷检测方法，将其作为骨干网络集成到级联Mask R-CNN中，实现了高效的PCB表面检测。Fontana等人开发了开源PCB数据集SolDef_AI，并使用Mask R-CNN算法实现了创新的缺陷检测方法。然而，两阶段检测器计算复杂度高、推理速度慢，难以满足工业实时检测需求。相比之下，一阶段深度学习方法采用端到端的统一结构，直接从输入图像预测目标类别和位置，在保持精度的同时显著提高了速度，更符合工业实时检测的需求。

一阶段深度学习方法主要包括SSD（Single Shot MultiBox Detector）和YOLO系列。SSD是一种早期的一阶段检测器，通过多尺度特征图进行检测，提取不同层次的特征来处理不同大小的目标。Wan等人提出了一种带有数据扩展策略的半监督缺陷检测方法（DE-SSD）。通过使用批量添加策略（BA-SSL）减少未标注数据的干扰，并用其他数据集的标注样本扩展目标数据集，在DeepPCB数据集上比之前的方法至少提高了4.7%的mAP。Shi等人提出了用于微小PCB缺陷检测的富语义单阶段检测器（SSDT）。该模型通过语义增强模块融合不同层次的特征，并将深层语义传播到浅层，结合注意力机制和shuffle模块消除混叠效应，达到了81.3%的mAP。然而，SSD高度依赖锚框机制，且采用简单的特征融合，对极微小目标的定位和召回往往不稳定。YOLO系列在特征融合和检测头设计上不断进化，在保证实时性能的同时对小目标检测更加友好，且拥有成熟的工程部署生态体系。因此，YOLO在学术研究和工业检测中都得到了更广泛的应用。

# 2.2 基于YOLO的PCB缺陷检测

作为一阶段目标检测器的代表，YOLO系列因其出色的速度与精度平衡被广泛应用于工业检测。从YOLOv5到YOLOv11，骨干网络、特征增强融合和检测头的持续优化使检测性能稳步提升。YOLOv5引入了Focus结构和CSP模块；YOLOv7提出E-ELAN实现高效特征聚合；YOLOv8采用了解耦头和无锚框设计；YOLOv11进一步优化了C3K2模块和检测效率。虽然最新的YOLOv13提出了基于超图的自适应相关增强（HyperACE）机制，利用可学习的超边构建模块自适应探索顶点间的高阶相关性，但该机制依赖于足够的顶点（像素）信息来构建有意义的高阶关系。在PCB表面缺陷检测场景下，极微小缺陷提供的特征基础严重不足，导致HyperACE机制的投入产出比极低，难以发挥作用。因此，本研究采用YOLOv11作为基线模型，针对PCB缺陷检测的具体特点进行有针对性的改进。

在PCB缺陷检测领域，研究人员基于YOLO框架进行了大量改进。在注意力机制方面，Ming等人提出了YOLO-HMC，将YOLOv5与改进的多卷积块注意力模块（MCBAM）相结合，通过增强通道与空间特征的交互来强化模型的特征提取能力。Li等人引入了基于C3-Faster的SimAM无参注意力机制C3F-SimAM-YOLO，在不增加参数量的情况下推断三维注意力权重。Yan等人提出了基于YOLOv5s框架的新型GS-YOLO网络，设计了GA-SPPF模块提取全局信息并与SPPF模块的局部信息相结合，帮助模型同时学习局部和全局特征。然而，这些注意力机制存在共同的局限：大多数采用固定感受野或通用多尺度设计，未能针对微小PCB缺陷的特定尺度分布进行优化。

此外，部分研究人员从特征提取、增强和融合方面改进了YOLO模型，使其更适合PCB表面缺陷检测。Zhou等人提出了TDD-YOLO，其骨干网络采用四层ME结构整合更多低层信息并提取有效特征。Mo等人提出了基于YOLOv5的SE-ENv2 GC-Neck TSCODE（SGT），集成SE-ENv2骨干以保留更多微小缺陷的细节和位置信息，同时强调关键特征。He等人提出了ABF-YOLO，引入嵌入式BiFusion模块促进多尺度信息融合。然而，这些方法主要关注网络架构调整，忽略了损失函数和上采样模块对微小目标检测的关键影响。基于IoU的损失函数对微小目标的位置偏差高度敏感，导致训练时梯度不稳定。同时，传统的基于插值的上采样方法容易模糊弱边缘纹理，导致微小缺陷特征在融合前就丢失了。综上所述，尽管上述方法提高了PCB缺陷检测性能，但在微小缺陷的细节保留和针对性尺度建模方面仍存在不足，为进一步研究留下了空间。

# 3 方法

# 3.1 SME-YOLO整体架构

![](images/def25511ac8d0a165fea92b68fe16a8424d4d033e19ee033fedd8f05ade3de79.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
    A["Input"] --> B["Conv"]
    B --> C["Conv"]
    C --> D["C3K2"]
    D --> E["Conv"]
    E --> F["C3K2"]
    F --> G["Conv"]
    G --> H["C3K2"]
    H --> I["Conv"]
    I --> J["MSCA"]
    J --> K["SPFF"]
    K --> L["C2PSA"]
    
    M["SME-YOLO"] --> N["Output"]
    
    subgraph Backbone
        B
        C
        D
        E
        F
        G
        H
        I
        J
        K
        L
    end
    
    subgraph Neck
        M
        N
        O["Detect"]
        P["Conv"]
        Q["Concat"]
        R["EUCB"]
        S["C3K2"]
        T["Concat"]
        U["EUCB"]
    end
    
    subgraph Head
        N
        O
        P
        Q
        R
        S
        T
        U
    end
    
    style M fill:#f9f,stroke:#333
    style N fill:#ccf,stroke:#333
    style O fill:#cfc,stroke:#333
    style P fill:#fcc,stroke:#333
    style Q fill:#fcc,stroke:#333
    style R fill:#ffc,stroke:#333
    style S fill:#ffc,stroke:#333
    style T fill:#ffc,stroke:#333
    style U fill:#ffc,stroke:#333
    style V fill:#cfc,stroke:#333
    style W fill:#cfc,stroke:#333
    style X fill:#cfc,stroke:#333
    style Y fill:#cfc,stroke:#333
    style Z fill:#cfc,stroke:#333
```
</details>

图1：SME-YOLO整体架构。

YOLOv11是一种一阶段目标检测模型，延续了YOLO系列"端到端检测"的设计理念。该模型提供五个不同规模的版本：n（纳米）、s（小）、m（中）、l（大）和x（超大），以满足不同应用场景的需求。考虑到工业PCB缺陷检测对实时性和资源消耗的严格限制，本研究选择YOLOv11n作为基线模型。在此基础上，提出的SME-YOLO保留了YOLO系列的经典三阶段架构，包括Backbone（骨干网络）、Neck（颈部网络）和Head（检测头）。完整网络结构如图1所示。

骨干网络负责提取多尺度特征。在本研究中，第8层的C3k2模块被多尺度聚焦注意力（MSFA）模块替代。MSFA模块通过具有不同感受野的并行分支感知多尺度特征，其卷积核配置针对PCB缺陷的尺度分布进行了专门优化，采用双同尺度分支形成隐式集成效应。颈部网络处理特征融合和信息传播。在这里，上采样模块被优化为高效上采样卷积块（EUCB）。该模块在恢复空间分辨率的同时增强特征表达和细节保留，从而提高微小缺陷的特征可分性和召回率。检测头作为网络的最终输出层，将特征图映射到检测结果，输出PCB缺陷的位置和类别信息。在训练过程中，NWDLoss取代了原始的CIoU Loss。通过将边界框建模为高斯分布，并利用归一化Wasserstein距离作为度量，NWDLoss提高了微小目标的定位鲁棒性。

# 3.2 改进内容说明

# 3.2.1 NWDLoss：归一化Wasserstein距离损失

基于IoU的损失广泛应用于目标检测中的边界框回归。给定预测框$B_p = (x_p, y_p, w_p, h_p)$和真实框$B_g = (x_g, y_g, w_g, h_g)$，IoU定义为：

$$
\mathrm{IoU} = \frac {\left| B _ {p} \cap B _ {g} \right|}{\left| B _ {p} \cup B _ {g} \right|}. \tag{1}
$$

然而，IoU对小目标定位误差高度敏感。如图2所示，当目标是正常大小的面部时，预测框的微小像素偏移仅使IoU略微下降（从0.81降至0.66）。而对于PCB表面缺陷这类极小目标，相同的偏移会导致急剧下降（从0.39降至0.14），导致训练不稳定和微小缺陷定位精度下降。

![](images/84b876ba1c7ab544bc26d394e881021bd0131b0f4bf2c437d991dd9b09f50315.jpg)

<details>
<summary>text_image</summary>

Diagram showing a green circuit board with pin connections and a grid-based selection of colored squares, likely illustrating a logic or logic concept.
</details>

(a) 极小尺度目标

![](images/09ca146441047babf463cbb260cb58531b71e512f7f04da20532f9a3a4dfcf7f.jpg)

<details>
<summary>natural_image</summary>

Illustration of two male figures with a magnified inset showing their face, alongside a grid-based diagram with colored squares (no text or symbols)
</details>

(b) 正常尺度目标
图2：IoU对小目标和常规目标位置偏差敏感性的比较。

为了缓解IoU对小目标的敏感性，我们引入NWDLoss。核心思想是将边界框建模为二维高斯分布，通过分布间距离而非传统的几何IoU来衡量相似性。对于边界框$\boldsymbol{B} = (c_x, c_y, w, h)$，将其建模为二维高斯分布$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$，其中均值向量μ和协方差矩阵Σ设置为：

$$
\mu = \left[ \begin{array}{l} c _ {x} \\ c _ {y} \end{array} \right], \quad \Sigma = \operatorname{diag} \left(\frac {w ^ {2}}{4}, \frac {h ^ {2}}{4}\right). \tag{2}
$$

基于此高斯建模，两个边界框之间的平方二阶Wasserstein距离为：

$$
W _ {2} ^ {2} \left(\mathcal{N} _ {p}, \mathcal{N} _ {g}\right) = \| \mu_ {p} - \mu_ {g} \| _ {2} ^ {2} + \| \Sigma_ {p} ^ {1 / 2} - \Sigma_ {g} ^ {1 / 2} \| _ {F} ^ {2}, \tag{3}
$$

其中$\| \cdot \| _ {F}$表示Frobenius范数。

为将度量归一化到[0,1]区间，我们定义归一化Wasserstein距离（NWD）为：

$$
\mathrm{NWD} = \frac {W _ {2} ^ {2} \left(\mathcal{N} _ {p} , \mathcal{N} _ {g}\right)}{C}, \tag{4}
$$

其中C是与目标尺度相关的归一化常数。

边界框回归损失定义为：

$$
\mathcal{L} _ {\mathrm{NWD}} = 1 - \mathrm{NWD}. \tag{5}
$$

与IoU损失相比，NWDLoss通过分布距离度量平滑了由小定位误差引起的梯度波动，带来更稳定的训练和更高的微小缺陷定位精度。

# 3.2.2 MSFA：多尺度聚焦注意力

PCB表面纹理高度相似，缺陷通常微小、多样且尺度差异显著。传统的C3K2模块主要通过层堆叠扩大感受野。这种方法可能导致微小目标在层级传递过程中丢失细粒度细节信息，削弱其边缘和纹理。此外，单一感受野难以满足不同尺度缺陷的特征需求，限制了模型对多尺度缺陷的适应性。为解决这些问题，提出了多尺度注意力机制。这些机制通过不同核大小的分支形成不同的感受野，使模型能够动态选择更适合不同缺陷大小的尺度。然而，它们的设计通常假设目标尺度在各区间呈均匀分布，这与数据集的实际尺度分布通常不一致。对PKU-PCB数据集的统计分析表明，缺陷尺度并非均匀分布；约72.3%的缺陷占原始图像面积的0.08%-0.1%，呈现出明显的主导尺度范围。为此，本研究提出了聚焦主导尺度的多尺度聚焦注意力（MSFA）模块。具体而言，该模块从以下三个方面进行优化：

尺度聚焦：采用聚焦的卷积核配置而非均匀配置，专门针对数据集的主导尺度范围，从而强化关键尺度的特征提取能力。

隐式集成：保留多分支并行结构，利用具有相同拓扑但独立参数的分支实现隐式模型集成，增强特征表示的鲁棒性和泛化能力。

计算效率优化：移除冗余的大目标分支。考虑到PCB缺陷主要是微小目标，大感受野分支对检测精度的贡献很小。移除它们能有效降低计算开销，同时提高检测精度。

MSFA的详细结构如图3所示。MSFA模块由三个核心组件构成：聚焦增强型多尺度深度可分离卷积、通道混合层和卷积注意力层。

![](images/567cecb95bb401cbdf3a1207e1ee0bf02af9046aea6f719cc34f3284ce49534c.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph LR
    A["DWC 5×5"] --> B["DWC 1×11"]
    A --> C["DWC 1×11"]
    A --> D["DWC 1×9"]
    B --> E["DWC 11×1"]
    C --> F["DWC 11×1"]
    D --> G["DWC 9×1"]
    E --> H["+"]
    F --> H
    G --> H
    H --> I["Conv 1×1"]
    I --> J["×"]
    J --> K["Output"]
    style A fill:#f9f,stroke:#333
    style K fill:#bbf,stroke:#333
```
</details>

图3：MSFA模块整体结构。

1）聚焦增强型多尺度深度可分离卷积 MSFA模块采用三分支并行深度可分离卷积结构。卷积核配置由两组双分支（1×11和11×1）和一个辅助分支（1×9和9×1）组成。两个双分支具有相同的核大小但独立学习参数，对PCB缺陷的主导尺度范围进行双重特征提取。虽然它们的拓扑结构相同，但独立的参数初始化和更新使它们能够学习互补的特征表示，形成隐式集成效应。辅助分支保留较小的尺度以捕获更精细的局部特征，从尺度上对11×11分支进行补充。移除冗余的大尺度分支：考虑到PCB缺陷主要是微小目标，大感受野分支对检测精度的贡献有限。移除它们显著降低了计算成本。

2）通道混合层 多分支特征提取后，首先沿通道维度拼接特征。随后，1×1卷积促进分支间通道信息的交互和融合：

$$
F _ {\text {mixed}} = \operatorname{Conv} _ {1 \times 1} (\operatorname{Concat} (F _ {1}, F _ {2}, F _ {3}, F _ {4})) \tag{6}
$$

通道混合层不仅整合了不同分支的特征信息，还通过可学习的通道权重自适应调整各分支的贡献，使模型能够根据输入内容动态平衡多尺度特征的融合比例。

3）卷积注意力层 为了进一步增强模型关注关键缺陷区域的能力，MSFA集成了轻量级卷积注意力机制。通过1×1卷积生成空间注意力权重图，然后自适应地对融合特征进行加权：

$$
F _ {\text {output}} = F _ {\text {input}} \odot \sigma (F _ {\text {mixed}}) \tag{7}
$$

其中σ是Sigmoid激活函数，⊙表示逐元素乘法。这种注意力机制使模型能够自适应增强缺陷区域的特征响应，同时抑制背景噪声干扰。

所提出的多尺度聚焦注意力模块通过聚焦主导尺度，与传统多尺度注意力机制相比，通过将计算资源集中在高密度尺度区域实现了更高效的检测。根据Xie等人在ResNeXt中的研究，增加并行分支的基数比简单增加网络深度或宽度更能提高模型性能。虽然双分支具有相同的拓扑结构，但其独立的参数空间使它们能够在训练过程中学习有差异的特征表示，产生类似于模型集成的效果，有效增强了模型的检测性能。

# 3.2.3 EUCB：高效上采样卷积块

在颈部网络中，使用特征上采样来恢复深层特征图的分辨率，以便与浅层的高分辨率特征进行融合。YOLOv11使用双线性插值进行上采样，该方法通过邻域像素的加权平均生成新像素值。这种方法容易模糊或稀释PCB表面缺陷的边缘，严重降低特征表示，严重影响检测精度。为了增强上采样过程中恢复缺陷边缘细节的能力，本文引入了高效上采样卷积块（EUCB）。其处理流程如图4所示。

![](images/001abf6cc62beb154ac937158c80a61933eb35971a4aeb8deeef935293bd85d4.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph LR
    A["2x Conv Layer"] -->|Up 2x| B["DWC 3x3"]
    B -->|DWC 3x3| C["BN&Relu"]
    C -->|Conv 1x1| D["Final Layer"]
```
</details>

图4：EUCB模块流程图。

首先，将输入特征图的分辨率扩展至原来的两倍，以与跳跃连接的特征对齐。然后，对上采样后的特征应用3×3深度可分离卷积进行局部邻域建模和特征重组。这一步缓解了PCB缺陷边缘的模糊和稀释问题。随后，特征经过归一化和ReLU激活，加速收敛的同时引入非线性以增强特征表达。最后，执行1×1卷积以减少通道数，匹配下一阶段的通道数。计算过程如下：

$$
EUCB(x) = C_{1 \times 1} (\text{ReLU}(\text{LU}(\text{BN}(\text{DWC}(\text{Up}(x))))))) \tag{8}
$$

# 4 实验

# 4.1 实验环境配置

所有实验均在Windows 10平台上进行，模型基于PyTorch 2.4.1和Python 3.11.14实现。训练和推理均在配备NVIDIA GeForce RTX 3060 Laptop GPU（6GB显存）和CUDA 12.1的环境中进行。CPU为AMD Ryzen 7 5800H处理器，系统内存为16GB。训练阶段加载官方预训练权重以加速收敛。epoch设置为100，batch size设置为16，并配置了早停耐心值为60。

# 4.2 数据集

本研究使用PKU-Market-PCB数据集验证方法。该数据集由北京大学深圳研究生院智能机器人开放实验室发布，专门用于PCB表面缺陷检测研究。它包含1386张高分辨率PCB图像，涵盖六种常见缺陷类型：漏孔（Missing hole）、鼠咬（Mouse bite）、开路（Open circuit）、短路（Short）、毛刺（Spur）和多余铜（Spurious copper），如图5所示。漏孔是指本应存在但被堵塞或未钻孔的过孔，可能导致元器件装配失败。鼠咬是板边缘的小缺口，长期使用可能导致PCB断裂失效。开路是本应连接的导电走线发生断裂，直接导致PCB功能失效。短路是指本应隔离的导体意外连接，可能损坏元器件。毛刺是金属板表面的凸起，容易引起漏电和短路。多余铜是指不必要的多余铜箔或铜点，容易导致短路。

![](images/8c77aa4a2975540b506e27c7148bf374581f75000976a9cbea79e2a177799008.jpg)
图5：六种PCB表面缺陷类型。

六种缺陷类型的样本数量、比例、平均面积和平均面积占比如表1所示。每种缺陷类别分布均匀，约占总数的16%，每种缺陷类型占据的面积都很小，约为图像面积的0.1%。数据集按8:1:1的比例划分为训练集、验证集和测试集，确保相互独立。

表1：六种缺陷类型的样本数量、比例、平均面积和平均面积占比。

| 缺陷类型 | 样本数量 | 比例 | 平均面积（像素²） | 平均图像面积占比 |
|----------|----------|------|-------------------|------------------|
| 漏孔 | 1194 | 17.03% | 4620.16 | 0.08% |
| 鼠咬 | 1176 | 16.77% | 3895.58 | 0.07% |
| 开路 | 1131 | 16.13% | 2674.74 | 0.05% |
| 短路 | 1146 | 16.35% | 7327.28 | 0.13% |
| 毛刺 | 1173 | 16.73% | 5047.77 | 0.09% |
| 多余铜 | 1191 | 16.99% | 5427.00 | 0.09% |

# 4.3 评估指标

为全面评估所提方法的有效性，本研究采用广泛使用的标准化指标：精确率（P）、召回率（R）和平均精度均值（mAP）。这些指标定义如下：

$$
P = \frac {TP}{TP + FP} \tag{9}
$$

$$
R = \frac {TP}{TP + FN} \tag{10}
$$

$$
mAP = \frac {\sum_{q=1}^{Q} AP(q)}{Q} \tag{11}
$$

其中，精确率表示预测为正的缺陷样本中正确预测的比例。召回率表示所有真实正样本中被正确检测的比例。mAP通过对所有目标类别的平均精度（AP）取平均值获得，全面评估模型的检测性能。

# 4.4 训练结果

在严格划分的PKU-Market-PCB数据集上训练所提出的SME-YOLO后，训练和验证结果如图6所示。损失值在前20-50个epoch内迅速下降，模型在100个epoch内快速收敛。训练集和验证集的整体趋势基本一致，最终趋于收敛。

![](images/5a49c1aa3b96cb2593ebad9baab9fab3845b5124dc282a06d58964cd4c135146.jpg)

<details>
<summary>line</summary>

| Step | train/box_loss |
| ---- | -------------- |
| 0    | 0.5            |
| 10   | 0.2            |
| 20   | 0.15           |
| 30   | 0.13           |
| 40   | 0.12           |
| 50   | 0.11           |
| 60   | 0.105          |
| 70   | 0.102          |
| 80   | 0.101          |
| 90   | 0.1005         |
| 100  | 0.1002         |
</details>

![](images/e1a11415f56e0d9666ac0fecd3c10f8ac8cc3453950616270cc0d4bbcdfe4cf3.jpg)

<details>
<summary>line</summary>

| train/cls_loss | results | smooth |
| -------------- | ------- | ------ |
| 0              | 8.0     | 8.0    |
| 10             | 4.5     | 4.5    |
| 20             | 2.5     | 2.5    |
| 30             | 1.5     | 1.5    |
| 40             | 1.0     | 1.0    |
| 50             | 0.8     | 0.8    |
| 60             | 0.7     | 0.7    |
| 70             | 0.6     | 0.6    |
| 80             | 0.5     | 0.5    |
| 90             | 0.4     | 0.4    |
| 100            | 0.3     | 0.3    |
</details>

![](images/2510fa61f18459b8f582efd2efc2211d1f0448059db74c05150279283750518a.jpg)

<details>
<summary>line</summary>

| Epoch | train/dfI_loss |
|-------|----------------|
| 0     | 1.7            |
| 10    | 1.0            |
| 20    | 0.95           |
| 30    | 0.92           |
| 40    | 0.91           |
| 50    | 0.90           |
| 60    | 0.89           |
| 70    | 0.88           |
| 80    | 0.87           |
| 90    | 0.86           |
| 100   | 0.85           |
</details>

![](images/9da5f53c12db4283d081eac65d51a0daf79a34f3836eef1ef42404e4bf2d99c5.jpg)

<details>
<summary>line</summary>

| x  | metrics/precision(B) |
|----|------------------------|
| 0  | 0.0                    |
| 10 | 0.4                    |
| 20 | 0.8                    |
| 30 | 0.9                    |
| 40 | 0.95                   |
| 50 | 0.97                   |
| 60 | 0.98                   |
| 70 | 0.99                   |
| 80 | 0.995                  |
| 90 | 0.998                  |
| 100| 1.0                    |
</details>

![](images/2c9d04fbb0f10f3bf9e359c10cd737a1d5628b1f3a659ea1c5983163ed1c59a7.jpg)

<details>
<summary>line</summary>

| x  | y    |
|----|------|
| 0  | 0.0  |
| 10 | 0.5  |
| 20 | 0.7  |
| 30 | 0.8  |
| 40 | 0.85 |
| 50 | 0.9  |
| 60 | 0.92 |
| 70 | 0.93 |
| 80 | 0.94 |
| 90 | 0.95 |
| 100| 0.96 |
</details>

![](images/aeab6faf101003f9fd713df7a16524abff266319d7516609155442904a9dd769.jpg)

<details>
<summary>line</summary>

| Step | val/box_loss |
| ---- | ------------ |
| 0    | 0.28         |
| 10   | 0.18         |
| 20   | 0.15         |
| 30   | 0.13         |
| 40   | 0.12         |
| 50   | 0.11         |
| 60   | 0.11         |
| 70   | 0.11         |
| 80   | 0.11         |
| 90   | 0.11         |
| 100  | 0.11         |
</details>

![](images/7e07861743dcf6b557e47b678f41c057ad83e8c72332b0c02151cbd99c1b1aef.jpg)

<details>
<summary>line</summary>

| x  | val/cls_loss |
|----|--------------|
| 0  | 4.5          |
| 10 | 2.8          |
| 20 | 1.8          |
| 30 | 1.4          |
| 40 | 1.2          |
| 50 | 1.1          |
| 60 | 1.05         |
| 70 | 1.02         |
| 80 | 1.01         |
| 90 | 1.005        |
| 100| 1.0          |
</details>

![](images/ccc1e518bb5e6802678127d2a35d2b39e4401d588002e4e88fe7252b812ee34f.jpg)

<details>
<summary>line</summary>

| Step | val/dfl_loss |
| ---- | ------------ |
| 0    | 1.25         |
| 10   | 1.05         |
| 20   | 0.98         |
| 30   | 0.96         |
| 40   | 0.95         |
| 50   | 0.94         |
| 60   | 0.93         |
| 70   | 0.92         |
| 80   | 0.91         |
| 90   | 0.91         |
| 100  | 0.91         |
</details>

![](images/9e05e21d35ed0bf369a5d5debaffa3ceaa45415bd8ecc8be1231140a5bc8b4b7.jpg)

<details>
<summary>line</summary>

| x  | y    |
|----|------|
| 0  | 0.0  |
| 10 | 0.4  |
| 20 | 0.6  |
| 30 | 0.7  |
| 40 | 0.8  |
| 50 | 0.85 |
| 60 | 0.88 |
| 70 | 0.9  |
| 80 | 0.92 |
| 90 | 0.93 |
| 100| 0.94 |
</details>

![](images/c93d83957c0d373009c05f57e48f805ec52bae31111c8d78feadedf56ea70781.jpg)

<details>
<summary>line</summary>

| x  | metrics/mAP50-95(B) |
|----|---------------------|
| 0  | 0.0                 |
| 10 | 0.2                 |
| 20 | 0.3                 |
| 30 | 0.35                |
| 40 | 0.4                 |
| 50 | 0.42                |
| 60 | 0.44                |
| 70 | 0.45                |
| 80 | 0.46                |
| 90 | 0.47                |
| 100| 0.48                |
</details>

图6：SME-YOLO的训练结果。

在相同的测试集上测试训练好的模型和基线模型后，结果如表2所示。SME-YOLO在所有六种缺陷类型上都表现出改进的检测性能。除"漏孔"外（因其特征明显且在基线模型中已接近饱和，mAP接近1.0），所有其他检测缺陷的mAP都提高了约2%。

表2：SME-YOLO和基线模型在测试集上的检测结果。

| 模型 | 漏孔 | 鼠咬 | 开路 | 短路 | 毛刺 | 多余铜 |
|------|------|------|------|------|------|--------|
| YOLOv11 | 0.983 | 0.878 | 0.969 | 0.971 | 0.876 | 0.893 |
| SME-YOLO | 0.984 | 0.897 | 0.986 | 0.992 | 0.928 | 0.913 |

# 4.5 性能比较

为验证所提SME-YOLO模型的优越性，本研究在同一实验环境下将其检测性能与多个代表性模型进行比较。结果如表3和图7所示。SME-YOLO在六种缺陷类型中的五种获得了最高mAP，唯一例外是"漏孔"（其mAP已接近饱和）。

表3：SME-YOLO与代表性模型的性能比较。

| 模型 | 漏孔 | 鼠咬 | 开路 | 短路 | 毛刺 | 多余铜 |
|------|------|------|------|------|------|--------|
| YOLOv5 | 0.983 | 0.808 | 0.882 | 0.952 | 0.854 | 0.834 |
| YOLOv8 | 0.986 | 0.834 | 0.904 | 0.974 | 0.881 | 0.839 |
| YOLOv10 | 0.983 | 0.804 | 0.909 | 0.946 | 0.860 | 0.777 |
| YOLOv11 | 0.983 | 0.878 | 0.969 | 0.971 | 0.876 | 0.893 |
| SME-YOLO | 0.984 | 0.897 | 0.986 | 0.992 | 0.928 | 0.913 |

图7：在六种缺陷类型上与最先进模型的mAP@0.5比较。

![](images/e8150ab5481b30ad3139ad0ae10386c259b0877ed1c9d7972f24505a82c85a87.jpg)

如表4所示，SME-YOLO模型展现出整体优越的性能。SME-YOLO在所有模型中实现了最高的mAP@0.5（0.950）、mAP@0.95（0.480）、精确率（0.970）和召回率（0.910）。与YOLOv11相比，分别提高了2.2%、0.2%、4%和1.8%。为进一步验证模型的有效性和优越性，本研究将上述模型应用于随机选取的PCB表面缺陷图像。结果如图8所示。与其他模型相比，SME-YOLO提供了更准确的缺陷区域定位和分割，具有更高的置信度。

表4：模型整体性能比较。

| 模型 | P | R | mAP@0.5 | mAP@0.5:0.95 |
|------|---|---|---------|--------------|
| YOLOv5 | 0.943 | 0.817 | 0.885 | 0.425 |
| YOLOv8 | 0.951 | 0.851 | 0.903 | 0.438 |
| YOLOv10 | 0.888 | 0.801 | 0.880 | 0.425 |
| YOLOv11 | 0.930 | 0.892 | 0.928 | 0.478 |
| SME-YOLO | 0.970 | 0.910 | 0.950 | 0.480 |

图8：消融实验结果测试图。

![](images/d341c639245cc15ef215e395bb3327eed40440f5a3175917a25afb52ff2c244b.jpg)

<details>
<summary>text_image</summary>

Missing hole
Mouse bite
Open circuit
Short
Spur
Spurious copper
YOLOv5
Missing hole 0.85
Mouse bite 0.80
Short 0.79
Spur 0.79
YOLOv8
Missing hole 0.75
Mouse bite 0.64
Open circuit 0.89
Short 0.73
Spurious copper 0.76
YOLOv10
Missing hole 0.82
Mouse bite 0.62
Open circuit 0.65
Short 0.70
Spur 0.77
YOLOv11
Missing hole 0.53
Mouse bite 0.76
Open circuit 0.64
Short 0.76
Spur 0.73
SME-YOLO
Missing hole 0.86
Mouse bite 0.85
Open circuit 0.84
Short 0.86
Spur 0.85
Spurious copper 0.83
</details>

# 4.6 消融实验

为验证三个改进模块——NWDLoss、EUCB和MSFA——对模型性能的贡献，本研究对SME-YOLO进行了消融实验。结果如表5所示。当仅将基线YOLOv11的损失函数优化为NWDLoss时，mAP@0.5从0.928提高到0.939。这一改进归因于NWDLoss相比传统基于IoU的损失对小目标边界偏差具有更强的鲁棒性。在存在微小目标的情况下，即使轻微的定位误差也会导致IoU大幅波动，而NWDLoss能提供更稳定的梯度和更有效的回归监督，从而增强小缺陷的定位和检测。引入EUCB上采样模块后，mAP@0.5进一步提高到0.946（提高0.7%）。这是因为EUCB通过更有效的特征上采样和细节恢复，增强了高分辨率特征中边缘和纹理信息的保真度，提高了多尺度特征融合质量。从而实现对微小和弱纹理缺陷更全面的表示。额外集成MSFA注意力模块后，模型在P、R和mAP指标上达到最优（mAP@0.5提高到0.950，mAP@0.5:0.95提高到0.480）。MSFA在多尺度特征中自适应强调关键缺陷相关区域和尺度信息，增强了特征选择性和跨尺度融合效率。通过减少假阳性同时提高召回率，实现了整体性能的进一步提升。总体而言，三项改进表现出良好的互补性，使模型在保持低计算开销的同时获得优异的检测结果。

表5：SME-YOLO改进模块贡献的消融实验。

| 模型 | P | R | mAP@0.5 | mAP@0.5:0.95 | GFLOPs |
|------|---|---|---------|--------------|--------|
| YOLOv11 | 0.930 | 0.892 | 0.928 | 0.478 | 6.3 |
| +NWDLoss | 0.955 | 0.902 | 0.939 | 0.478 | 6.3 |
| +NWDLoss+EUCB | 0.962 | 0.907 | 0.946 | 0.478 | 7.3 |
| +NWDLoss+EUCB+MSFA | 0.970 | 0.910 | 0.950 | 0.480 | 7.1 |

# 5 结论

本研究提出了SME-YOLO，一种专门针对极微小PCB表面缺陷的实时目标检测器。引入的NWDLoss有效缓解了IoU对微小目标位置偏差的敏感性。随后，本研究提出了多尺度聚焦注意力（MSFA）模块。通过锁定缺陷的主要分布尺度，MSFA有效抑制了无关背景噪声的干扰。在保证轻量化设计的同时，显著增强了模型聚合和表示多尺度缺陷特征的能力。最后，本文引入EUCB替代原始上采样模块，使用多尺度卷积逐步恢复微小目标的边缘和纹理细节。与当前流行的PCB缺陷检测模型相比，所提出的SME-YOLO展现出更优越的性能。

然而，本研究仍存在一定的局限性。实验仅在PKU-PCB数据集上进行了验证，该数据集的缺陷类别和样本规模相对有限。模型对更大规模的工业数据集（包含更多缺陷类型）的泛化能力还有待进一步验证。此外，尽管SME-YOLO在光照充足的数据集上取得了良好性能，但在更复杂的背景和更恶劣的成像条件下（如强反射、高动态光照或油污粉尘污染）尚未进行系统性测试。未来的研究将聚焦于收集来自真实生产线的数据，涵盖更多板型、更多缺陷类别和更多工况条件，以系统评估模型的泛化能力。同时，将致力于进一步提高在复杂背景下的鲁棒性和部署可用性，例如引入更有针对性的难例挖掘和数据增强策略。

# 参考文献

[1] Y. Gao, Z. Li, Y. Wang, and S. Zhu. A novel yolov5_es based on lightweight small object detection head for pcb surface defect detection. Scientific Reports, 14(1):23650, October 2024.   
[2] Yesong Wang, Binbin Wu, Lihua Zhang, Zhenyao Wang, Junwei Liu, Junjun Dong, and Jing Shi. Enhanced pcb defect detection via hsa-rtdetr on rt-detr. Scientific Reports, 15(1):31783, August 2025.   
[3] F. Yi, A. S. A. Mohamed, M. H. M. Noor, F. Che Ani, and Z. E. Zolkefli. Yolov8-dee: a high-precision model for printed circuit board defect detection. PeerJ Computer Science, 10:e2548, 2024.   
[4] A. Niaz, M. Umraiz, S. Soomro, and K. N. Choi. Vision transformer and mamba-attention fusion for high-precision pcb defect detection. PLOS ONE, 20(9):e0331175, 2025.   
[5] J. Kim, J. Ko, H. Choi, and H. Kim. Printed circuit board defect detection using deep learning via a skip-connected convolutional autoencoder. Sensors, 21(15):4968, July 2021.   
[6] X. Shen, Y. Xing, J. Lu, and F. Yu. Detection of surface defect on flexible printed circuit via guided box improvement in ga-faster-rcnn network. PLOS ONE, 18(12):e0295400, 2023.   
[7] Shengping Lv, Bin Ouyang, Zhihua Deng, Tairan Liang, Shixin Jiang, Kaibin Zhang, Jianyu Chen, and Zhuohui Li. A dataset for deep learning based detection of printed circuit board surface defect. Scientific Data, 11(1):811, July 2024.   
[8] G. Xiao, S. Hou, and H. Zhou. Pcb defect detection algorithm based on cdi-yolo. Scientific Reports, 14(1):7351, March 2024.

[9] R. Sha, Z. Zhang, X. Cui, and Q. Mu. A lightweight cross-scale feature fusion model based on yolov8 for defect detection in sewer pipeline. PLOS ONE, 20(8):e0330677, 2025.   
[10] Q. Zhao, S. Liu, S. Zhang, and B. Wang. Campus risk detection using the s-yolov10-sic network and a selfcalibrated illumination algorithm. Sci Rep, 15(1):24209, Jul 2025.   
[11] M. Zhang, Y. Hu, B. Xu, L. Luo, and S. Wang. Dsf-yolo for weld defect detection in x-ray images with dynamic staged fusion. Scientific Reports, 15(1):23305, July 2025.   
[12] J. Wang, C. Xu, W. Yang, and L. Yu. A normalized gaussian wasserstein distance for tiny object detection. arXiv, June 2022.   
[13] M. M. Rahman, M. Munir, and R. Marculescu. Emcad: Efficient multi-scale convolutional attention decoding for medical image segmentation. arXiv, May 2024.   
[14] Intelligent Robot Open Lab, Peking University Shenzhen Graduate School. Pku-market-pcb dataset. Shenzhen, China. Accessed: 2024-11-15.   
[15] A.-A. I. M. Hassanin, F. E. Abd El-Samie, and G. M. El Banby. A real-time approach for automatic defect detection from pcbs based on surf features and morphological operations. Multimedia Tools and Applications, 78(24):34437–34457, December 2019.   
[16] Yuanpei Chang, Ying Xue, Yu Zhang, Jingguo Sun, Zhangyuan Ji, Hewei Li, Teng Wang, and Jiancun Zuo. Pcb defect detection based on pso-optimized threshold segmentation and surf features. Signal, Image and Video Processing, 18(5):4327–4336, July 2024.   
[17] C. Cortes and V. Vapnik. Support-vector networks. Machine Learning, 20(3):273–297, September 1995.   
[18] L. Breiman. Random forests. Machine Learning, 45(1):5–32, October 2001.   
[19] Y. Freund and R. E. Schapire. A decision-theoretic generalization of on-line learning and an application to boosting. Journal of Computer and System Sciences, 55(1):119–139, August 1997.   
[20] Wei Zhang, Yi Lu, Tao Chen, and Jingwei Li. A random forest algorithm for pcb smd defect detection. IEEE Transactions on Components, Packaging and Manufacturing Technology, 15(5):1135–1142, May 2025.   
[21] Naifu Yao, Yongqiang Zhao, Seong G. Kong, and Yang Guo. Pcb defect detection with self-supervised learning of local image patches. Measurement, 221:113611, 2023.   
[22] R. Girshick. Fast r-cnn. arXiv, September 2015.   
[23] S. Ren, K. He, R. Girshick, and J. Sun. Faster r-cnn: Towards real-time object detection with region proposal networks. arXiv, January 2016.   
[24] K. He, G. Gkioxari, P. Dollár, and R. Girshick. Mask r-cnn. arXiv, January 2018.   
[25] Yulong Liu, Hao Wu, Youzhi Xu, Xiaoming Liu, and Xiujuan Yu. Automatic pcb sample generation and defect detection based on controlnet and swin transformer. Sensors, 24(11):3473, 2024.   
[26] Gianmauro Fontana, Maurizio Calabrese, Leonardo Agnusdei, Gabriele Papadia, and Antonio Del Prete. Soldef_ai: An open source pcb dataset for mask r-cnn defect detection in soldering processes of electronic components. Journal of Manufacturing and Materials Processing, 8(3):117, 2024.   
[27] Wei Liu, Dragomir Anguelov, Dumitru Erhan, Christian Szegedy, Scott Reed, Cheng-Yang Fu, and Alexander C. Berg. Ssd: Single shot multibox detector. In Computer Vision – ECCV 2016, volume 9905, pages 21–37, 2016.   
[28] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi. You only look once: Unified, real-time object detection. arXiv, May 2016.   
[29] Yusen Wan, Liang Gao, Xinyu Li, and Yiping Gao. Semi-supervised defect detection method with data-expanding strategy for pcb quality inspection. Sensors, 22(20):7971, 2022.   
[30] Wei Shi, Zhisheng Lu, Wei Wu, and Hong Liu. Single-shot detector with enriched semantics for pcb tiny defect detection. The Journal of Engineering, 2020(13):366–372, 2020.   
[31] C.-Y. Wang, A. Bochkovskiy, and H.-Y. M. Liao. Yolov7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors. In 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 7464–7475, Vancouver, BC, Canada, June 2023. IEEE.   
[32] Mengqi Lei, Siqi Li, Yihong Wu, Han Hu, You Zhou, Xinhu Zheng, Guiguang Ding, Shaoyi Du, Zongze Wu, and Yue Gao. Yolov13: Real-time object detection with hypergraph-enhanced adaptive visual perception. arXiv, September 2025.   
[33] Minghao Yuan, Yongbing Zhou, Xiaoyu Ren, Hui Zhi, Jian Zhang, and Haojie Chen. Yolo-hmc: An improved method for pcb surface defect detection. IEEE Transactions on Instrumentation and Measurement, 73:1–11, 2024.

[34] D. Li, F. Bai, S. Li, B. Liu, and L. He. El-pcbnet: An efficient and lightweight network for pcb defect detection. Measurement, 253:117719, September 2025.   
[35] G. Li, Y. Gan, W. Zhang, and H. Che. Gs-yolo: A lightweight and high-performance method for pcb surface defect detection. Expert Systems with Applications, 303:130583, March 2026.   
[36] Wen Zhou, Changyi Li, Zhiwei Ye, Qiyi He, Zhe Ming, Jingliang Chen, Fang Wan, and Zhenhua Xiao. An efficient tiny defect detection method for pcb with improved yolo through a compression training strategy. IEEE Transactions on Instrumentation and Measurement, 73:1–14, 2024.   
[37] C. Mo, Z. Hu, J. Wang, and X. Xiao. Sgt-yolo: A lightweight method for pcb defect detection. IEEE Transactions on Instrumentation and Measurement, 74:1–11, 2025.   
[38] Xiaoyao He and Mingyang Xie. Abf-yolo: A fine-grained pcb defect detection framework integrating axial attention and bidirectional feature fusion. IEEE Transactions on Consumer Electronics, 71(3):8562–8570, 2025.
