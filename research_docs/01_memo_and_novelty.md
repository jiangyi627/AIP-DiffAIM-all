# 项目决策备忘录与精准查新报告（ICME 2027 冲刺 & 大创项目）

> **文档用途**：本文件合并了项目的核心约束决策与 2023–2026 年精准查新结论，作为 `research_docs/01_memo_and_novelty.md` 供 Antigravity（CCFA-Skills / ARS）与 Gemini 双端共享，用于指导 Idea 内生耦合设计、防撞车校验与实验规划。

---

## 第一部分：项目决策备忘录

### 1. 目标与死线
* **投稿目标**：ICME 2027（CCF-B，Multimedia security, privacy and forensics 赛道），正文 **6 页双栏**，截稿日期 **2026 年 12 月 30 日**（5 周冲刺）。
* **同步产出**：中文大创申报书（与论文共用核心框架与实验结果）。
* **硬性止损节点**：**2026 年 12 月 2 日前**必须完成无伪影底座锁定与 30 张图迷你收益矩阵验证（确认特化策略间存在拮抗、混合策略严格占优）。

### 2. 算力与代码底座
* **硬件条件**：本地 8G（改代码/读文档）+ **24G 显存**（跑实验与批量生成，必要时多卡并行）。
* **首选底座**：**DiffAIM**（ACM MM 2025，开源，基于 SD v1.5，免重训练，Edit-Friendly 反演 + 后期截断步内循环梯度引导）。
* **备选兜底**：**WDP**（CVPR 2025，开源）；若 DiffAIM 在 24G 满血配置下仍有面部伪影且 2 天内未解决，立即切换至 WDP。

### 3. 已敲定研究方向（基于精准查新结果）
* **核心主线（方向 A，撞车风险：低）**：将**博弈论极小极大混合策略均衡**与**扩散式对抗人脸隐私保护**结合，直击 **Gap 1**（真实有损压缩信道、两阶段/扩散净化器如 FacePurifier / DiffPure 及逆向重建/自适应蒸馏反制下的脆弱性），在未知反制手段下给出可验证的最坏情况隐私保护下界。
* **核心防拒稿红线**：禁止做“2017 年 ICCV AIP 论文的扩散换皮版”（不能离线把现有扩散方法当黑盒跑表再套 Nashpy）；必须将用户的混合策略空间与**扩散采样/去噪引导参数**（如截断步内循环的信道免疫引导权重、扰动分布等）做**内生耦合**。
* **策略组件（降维吸收方向 B，原方向撞车风险：高）**：放弃将频域/时间步解耦作为独立主线，而是把可微信道变换（可微 JPEG、模糊/缩放）与轻量化去噪代理作为免疫（Vaccination）组件嵌入内循环，派生用户特化策略池 $\Theta^u$，并可结合 GAMAN 的动态深越界裕度思想强化鲁棒性。
* **谨慎扩展（方向 C，撞车风险：中）**：零妆容无目标躲避（Dodging）仅视进度作为消融或扩展项，5 周冲刺期以稳保方向 A 主线为先。

### 4. ICME 最小可行实验规划
* **数据集**：主测试集 CelebA-HQ（500 张）；辅助泛化验证 FFHQ（200 张，时间充裕时补充）。
* **评测协议**：4 个经典黑盒 FR 模型（IR152、IRSE50、FaceNet、MobileFace）在有损压缩与净化反制后的保护成功率（ASR）+ 视觉保真指标（SSIM、PSNR、FID/LPIPS）。
* **3 张核心表**：
  * **表 1**：博弈收益矩阵与极小极大混合策略均衡对比；
  * **表 2**：黑盒鲁棒性与视觉质量主对比（基线涵盖 DiffProtect、原版 DiffAIM/WDP 及 1 个传统/GAN 基线）；
  * **表 3**：核心模块消融实验。

### 5. 工具协作分工
* **Antigravity（已配 CCFA-Skills v0.12.1 + ARS）**：主战场，负责结合本地 DiffAIM 源码依次推进 `ccf-idea-optimizer` $\rightarrow$ `ccf-idea-reviewer` $\rightarrow$ ARS `/ars-plan` $\rightarrow$ `ccf-experiment-designer` $\rightarrow$ `ccf-research-engineer`，维护代码、实验脚本与论文草稿。
* **Gemini（当前笔记本）**：独立参谋部，依托笔记本内的《12 篇调研》与《精准查新报告》做跨文献核对、方案挑刺（交叉质检）与大创申报书转写。

---

## 第二部分：基于扩散模型的对抗式人脸隐私保护（2023–2026）精准查新与撞车风险评估

### 1. 查新核心结论
针对“人眼保留原身份、欺骗自动化人脸识别（Anti-Facial Recognition, AFR）”这一细分领域，基于 2023 至 2026 年计算机视觉与安全隐私顶会（CVPR、ICCV、ECCV、AAAI、ACM MM、PoPETs、ACM CCS、IEEE SaTML、IJCB 等）及 arXiv 预印本的系统查新结果显示，三个候选方向在撞车风险上呈现明显梯度：

* **方向 A（博弈论 + 扩散隐私保护与下界）—— 撞车风险：低**。2023–2026 年间尚未发现将混合策略纳什均衡或理论保护下界与扩散式人脸隐私保护结合的直接工作。
* **方向 B（频域/时间步解耦 + 抗有损信道与净化免疫）—— 撞车风险：高**。其核心子模块已分别被 ACM MM 2025（DiffAIM）、ECCV 2026（MIRAGE）、CVPR 2025（WDP）与 PoPETs 2025（DiffPrivate）占坑，且反扩散编辑赛道已广泛采用同类抗压缩与抗净化机制。
* **方向 C（无目标躲避 + 零妆容）—— 撞车风险：中**。尽管尚无同时满足“扩散模型 + 无外部目标人脸 + 零可见妆容”的顶会专攻论文直接撞车，但零妆容扩散 AFR 的基础框架已较为拥挤，单纯替换无目标损失函数容易被审稿人质疑为增量改进。

### 2. 赛道边界严格界定与排除清单

开展查新与论文写作时，需严格切割四类极易混淆的人脸隐私保护技术范式，防止威胁模型（Threat Model）失焦：

| 技术范式 | 人眼是否保留原身份 | 机器（FR）目标 | 典型 2023–2026 文献示例 | 与本查新关系 |
| :--- | :--- | :--- | :--- | :--- |
| **对抗式人脸隐私保护（Anti-FR）** | **是**（视觉高度保真，维持社交可用性） | **欺骗 FR 系统**（冒充他人或无目标躲避） | DiffProtect、Adv-Diffusion、DiffAM、WDP、DiffAIM、DiffPrivate、MASQUE、MIRAGE | **核心查新范围** |
| **纯换脸/视觉匿名化（Face Anonymization）** | **否**（主动替换为虚拟或他人面孔） | 消除原身份特征（供数据发布或脱敏） | NullFace（2026）、FaceAnonyMixer（2025）、IDCFace（2026） | **严格排除** |
| **隐私保护人脸识别（PPFR）** | **否**（隐藏视觉外貌以防人类窥视） | **允许合法 FR 准确识别** | DCTDP（ECCV 2022）、MinusFace（CVPR 2024）、PartialFace、WaveFace | **目标相反，严格排除** |
| **反扩散编辑/反定制化免疫（Anti-Customization / Anti-Editing）** | **是**（添加不可感知免疫扰动） | **破坏 T2I/换脸/编辑模型生成质量**（非直接欺骗 FR 检索） | GAP-Diff（NDSS 2025）、DCT-Shield（2025）、FaceShield（2024）、IDProtector（CVPR 2025）、FaceGuardian（IEEE SaTML 2026）、IdentityMask（IJCAI 2026） | **威胁模型不同，不计作直接撞车；但需警惕其抗压缩/抗净化机制向 Anti-FR 跨界渗透** |

**2025–2026 年攻防格局关键转折（强反制新基准）**：
* **FacePurifier**（IEEE Access, 2025 年 12 月）：专为人脸识别设计的两阶段扩散净化器，通过依次执行分辨率重建与色彩重建，在保留身份识别特征的前提下清除对抗扰动。
* **FaceLinkGen**（arXiv:2602.02914, 2026 年 2 月）：利用轻量级知识蒸馏直接击穿包括 WDP、PerceptFace 在内的多类感知保留型保护，在混合底库上将 Recall@1 提升至 55.2%–89.6%（以受保护图像查询未受保护底库时亦达 48.4%–89.6%）。

---

### 3. 方向 A 查新：博弈论与扩散隐私保护结合（撞车风险：低）

在 2023–2026 年的顶会与 arXiv 预印本中，尚未检索到将博弈论（Minimax 混合策略 / 纳什均衡）与扩散模型人脸隐私保护结合、并在未知反制手段（有损压缩、扩散净化、逆向重建）下提供理论隐私保护下界的论文。

#### 最接近的 3 篇具体论文对比

| 论文与作者 | 年份与发表渠道 | 核心机制 | 与方向 A 的本质差异 |
| :--- | :--- | :--- | :--- |
| **DivTrackee vs. DynTracker**（Wenshu Fan, Xiao Zhang 等） | **2025，ACM CCS**（arXiv:2501.06533） | 将抗人脸识别形式化为追踪者与被追踪者的双人安全博弈；针对动态扩充底库的强对手 DynTracker，基于 StyleGAN2（e4e 反演）引入随机辅助图像池与历史队列排斥损失，增强受保护人脸的特征多样性以抵御动态追踪。 | 1. **无均衡求解与理论下界**：仅表述为安全博弈，未引入混合策略、未求解纳什均衡，亦未推导保护下界；<br>2. **非扩散骨干**：基于 StyleGAN2；<br>3. **反制类型不同**：对抗“动态底库更新”，而非图像级压缩、扩散净化或逆向重建。 |
| **ARFP**（*Asymmetric Invertible Threat Learning: Reversible Privacy Defense for Face Recognition*） | **2026 年 5 月，arXiv**（2605.01217） | 面向可逆人脸隐蔽场景，提出修复感知对抗训练循环（ARAT），在训练中显式引入代理重建对手，增强对 CycleGAN、DiffPure 与有监督自适应逆向重建的抵抗力，同时支持授权密钥恢复与篡改指示。 | 1. **缺乏博弈均衡与数学下界**：属于对抗式代理训练，未构建混合策略纳什均衡或给出独立于反制选择的理论下界；<br>2. **非扩散骨干**：采用单步前向网络生成掩码；<br>3. 聚焦于密钥可逆隐蔽而非扩散生成轨迹的策略分配。 |
| **AIP**（*Adversarial Image Perturbation for Privacy Protection -- A Game Theory Perspective*，Seong Joon Oh 等） | **2017，ICCV**（arXiv:1703.09471，前扩散时代唯一直接先驱） | 将用户与识别器建模为双人常和博弈，构建扰动策略与反制策略的支付矩阵，求解混合策略纳什均衡，给出独立于识别器未知反制选择的识别率上界（隐私保护下界）。 | 1. **时代与底座完全不同**：基于早期 ConvNet 与像素级噪声，未涉及扩散潜空间、去噪动力学或视觉保真约束；<br>2. **反制集合过时**：未涵盖 DiffPure、FacePurifier、逆向重建或自适应蒸馏等现代深度反制手段。 |

#### 深度分析与立项警示
* **动机支撑扎实**：FacePurifier 的双阶段净化、FaceLinkGen 的自适应蒸馏击穿以及 Sun et al.（arXiv:2604.23688）揭示的真实串行图像变换脆弱性，共同暴露出“针对单一固定反制优化的静态扩散保护在面对未知反制组合时极易退化”的痛点。
* **核心防拒稿警示**：切忌仅将现有扩散方法（如 DiffProtect、WDP、DiffAIM）视作离散黑盒纯策略，离线统计支付矩阵再直接套用 Nashpy（即 ICCV 2017 的“扩散换皮版”）。必须将扩散模型本身的随机生成与引导参数（如噪声调度、潜空间/频带扰动分布、时间步引导权重或子策略采样分布）直接建模为保护者的结构化策略空间，实现博弈论与扩散采样过程的内生耦合。

---

### 4. 方向 B 查新：频域/时间步解耦与抗有损信道/净化免疫（撞车风险：高）

方向 B 的各个关键子模块已在 2025–2026 年顶会中被密集覆盖，且反扩散编辑赛道存在高度重叠的跨界方法。

#### 最接近的 3 篇 Anti-FR 具体论文对比

| 论文与作者 | 年份与发表渠道 | 核心机制 | 与方向 B 的本质差异 |
| :--- | :--- | :--- | :--- |
| **DiffAIM**（Liqin Wang 等） | **2025，ACM MM**（arXiv:2504.21646） | 在 LDM 中采用 Edit-friendly 潜映射与反向去噪梯度引导；核心提出**身份敏感时间步截断**，将对抗引导限制在去噪后期（$0.2T\text{--}0.3T$）以平衡视觉自然度与迁移攻击力，并测试了 JPEG 压缩、位深缩减与缩放下的鲁棒性。 | 1. **时间步解耦已高度重叠**（类似两阶段时间步控制如 $T_2 = 30$ 亦见于 CVPR 2025 的 Adv-CPG）；<br>2. **差异点**：未引入 DCT/DWT 频域解耦，JPEG 主要作事后评测而非环路内可微信道建模，未显式针对外部 DiffPure/FacePurifier 优化。 |
| **MIRAGE**（Atul Kumar, Akshay Agarwal） | **2026，ECCV** | 严格位于保留原身份的 Anti-FR 赛道；通过单层 **DWT** 将人脸分解为低频（LL）与高频（LH、HL、HH）子带，以交叉注意力 + AdaIN 仅在 **LL 低频子带**施加随机目标身份扰动，以 CBAM 在高频子带保持视觉细节，经 IDWT 重建。 | 1. **“频域低高频解耦 + 抗 JPEG”核心思路已直接撞车**（在 JPEG 压缩下 AdaFace 识别率由 70.24% 降至 64.02%）；<br>2. **差异点**：采用前馈注意力编码器与轻量细化网络，**并非基于扩散模型**，亦未显式对抗扩散净化器。 |
| **DiffPrivate**（Minh-ha Le, Niklas Carlsson） | **2025，PoPETs**（Vol. 2025, Issue 2, pp. 54–70） | 设计基于 SD 的 Perturb-based 与基于 DiffAE 的 Edit-based（语义潜码微调 + 关键点 $L_2$ 约束）双模式，重点验证了扩散语义潜空间保护相比 GAN 方法对 **DiffPure** 净化器的鲁棒性。 | 1. **抗 DiffPure 叙事与内部净化抑制均已被覆盖**（DiffProtect 亦报告过抗 DiffPure 韧性，CVPR 2025 的 **WDP** 专门削弱扩散内部净化效应）；<br>2. **差异点**：抗 DiffPure 属伴生收益，缺乏显式频域解耦与可微 JPEG / 外部净化免疫的联合优化。 |

#### 跨赛道强相关警示与降维处理策略
* **跨赛道重叠**：反扩散编辑/反定制化赛道已有 **GAP-Diff**（NDSS 2025，抗 JPEG）、**DCT-Shield**（arXiv 2025，量化 DCT 域免疫）、**FaceShield**（arXiv 2024，低通滤波掩码抗 JPEG）、**IdentityMask**（IJCAI 2026）与 **FaceGuardian**（IEEE SaTML 2026，潜流形投影抗 DiffPure 与真实退化）、**MYOPIA**（AAAI，含 JPEG/高斯模糊的 EOT）。
* **项目决策**：**放弃方向 B 作为独立主线**，将其中的可微 JPEG/模糊/缩放信道建模与轻量化抗净化免疫组件降维吸收，作为方向 A 博弈框架中的用户特化策略组件。

---

### 5. 方向 C 查新：无目标躲避与零妆容高保真保护（撞车风险：中）

绝大多数零妆容扩散方法均聚焦于有目标身份冒充（Targeted Impersonation），而高冒充成功率（ISR）并不等价于高躲避成功率（DSR）。**MASQUE**（arXiv:2503.10549）虽实现了无外部目标的扩散躲避，但依赖可见局部妆容。

#### 最接近的 3 篇具体论文对比

| 论文与作者 | 年份与发表渠道 | 核心机制 | 与方向 C 的本质差异 |
| :--- | :--- | :--- | :--- |
| **DiffProtect**（Jiang Liu, Rama Chellappa 等） | **2023 arXiv / 2026 Pattern Recognition**（Vol. 173） | 基于预训练 DiffAE 将人脸解耦为高层语义码与低层随机码，仅优化语义码并引入语义分割一致性损失。 | 虽在问题定义中涵盖躲避（dodging），但核心优化公式与主体黑盒评测均围绕指定目标人脸的有目标冒充展开，且面临扩散净化衰减与结构失真权衡。 |
| **DPS-attack**（Heng-Ru Zhang, Lei Liu） | **2026 年 10 月，Machine Vision and Applications** | 基于人脸解析构建细粒度语义先验作为分区重建约束，设计“身份攻击梯度 + 结构保持梯度”双梯度去噪引导。 | 非顶会；聚焦空间分区先验与几何不变性，未针对无目标躲避中缺乏固定锚点导致的优化方向发散与迁移下降提出专用机制。 |
| **PerceptFace**（Tao Wang, Yushu Zhang 等） | **2025 年 9 月，arXiv**（2509.11249） | 不依赖可见妆容，通过合成式保护在极小视觉变动下阻断机器身份提取。 | 技术路线属于合成式保护范式，而非基于扩散模型反演或去噪引导的零妆容无目标躲避框架。 |

#### 边缘动态与项目决策
* 需留意非扩散无目标基准 **SSM-Attack**（arXiv:2610.17323，在 $\text{FAR} = 0.01$ 操作点优化无目标躲避）、OpenReview 的交叉注意力 LoRA 零妆容预印本（附录含无目标抑制），以及 *LDM-PGD*、*DiffDAP*、*Adaptive Adversarial Interpolation* 等 2026 年末新文献。
* **项目决策**：因 5 周冲刺 ICME 时间紧迫，暂不以方向 C 为主线，仅在方向 A 主线稳步推进后视余力作为无目标躲避扩展或消融项（例如结合 GAMAN 动态非源边界思想）。

---

### 6. 综合选题策略总结

| 推荐路线 | 适配目标方向 | 撞车风险 | 核心差异化定位 |
| :--- | :--- | :--- | :--- |
| **首选主线（本项目锁定）：方向 A** | 博弈论极小极大均衡 + 扩散隐私下界 | **低** | 以扩散采样/截断步引导参数化保护者混合策略，在压缩、DiffPure/FacePurifier 与逆向重建构成的反制集下给出最坏情况隐私下界 |
| **降维融入：方向 B** | 可微信道/频域与抗净化免疫 | **高**（单独拼装风险高） | 作为策略组件嵌入方向 A 的用户特化策略空间 $\Theta^u$ |
| **视进度扩展：方向 C** | 零妆容无目标扩散躲避 | **中** | 若主线提前收官，可作为无外部目标场景下的扩展验证 |

---

### 7. 核心参考文献速查表（供写作与 `ARS_CLAIM_AUDIT` 核验）

* **DiffAIM** (ACM MM 2025): `https://arxiv.org/abs/2504.21646` | Code: `https://github.com/Liqin-Wang/DiffAIM`
* **WDP** (CVPR 2025): `https://openaccess.thecvf.com/content/CVPR2025/papers/Salar_Enhancing_Facial_Privacy_Protection_via_Weakening_Diffusion_Purification_CVPR_2025_paper.pdf` | Code: `https://github.com/parham1998/Facial-Privacy-Protection`
* **DiffPrivate** (PoPETs 2025): `https://petsymposium.org/popets/2025/popets-2025-0049.php`
* **DiffProtect** (arXiv 2023 / PR 2026): `https://arxiv.org/abs/2305.13625` | Code: `https://github.com/joellliu/DiffProtect/`
* **AIP** (ICCV 2017): `https://arxiv.org/abs/1703.09471` | Code: `https://github.com/coallaoh/AIP`
* **DivTrackee vs. DynTracker** (ACM CCS 2025): `https://arxiv.org/abs/2501.06533` | Code: `https://github.com/fiora6/divtrackee`
* **MIRAGE** (ECCV 2026): `https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/14263.pdf`
* **MASQUE** (arXiv 2025): `https://arxiv.org/abs/2503.10549`
* **FacePurifier** (IEEE Access 2025): `https://www.researchgate.net/publication/398846817_FacePurifier_Enhancing_Face_Identification_Robustness_against_Adversarial_Attacks_via_Two-Phase_Image_Restoration`
* **FaceLinkGen** (arXiv 2026): `https://arxiv.org/abs/2602.02914`
* **ARFP** (arXiv 2026): `https://arxiv.org/abs/2605.01217`
* **Real-World Serial Transformations Study** (Sun et al., arXiv 2026): `https://arxiv.org/abs/2604.23688`
* **GAN-Invert** (PoPETs 2026): `https://petsymposium.org/popets/2026/popets-2026-0037.pdf`
* **SSM-Attack** (arXiv 2026): `https://arxiv.org/abs/2610.17323`