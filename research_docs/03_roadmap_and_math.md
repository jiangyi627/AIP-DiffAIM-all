# SaddleGame-DiffAIM 技术路线、核心数学公式与 ICME 2027 章节论证蓝图（`/ars-plan` 四轮定稿版）

* **文档路径**：`research_docs/03_roadmap_and_math.md` ★（Antigravity × Gemini 双端置顶权威基准）
* **定稿时间**：2026-11-26（经 ARS `/ars-plan` 四轮苏格拉底决策与审稿压力测试全量锁定）
* **对齐上游文档**：
  * `research_docs/01_memo_and_novelty.md`（赛道边界、查新切割、双死线约束）
  * `research_docs/02_diffaim_repro.md` 与 `research_docs/pre_robustness_report.md`（`N=76` 512×512 本地复现与流形净化击穿实证）
  * `research_docs/03c_saddle_game_patch_handover.md`（三大隐患 `C-SG-01/02/03` 修补基线）
  * 本地源码：`DiffAIM/main.py`、`DiffAIM/config.py`、`DiffAIM/utils/attack_utils.py`、`DiffAIM/utils/attentionControl.py`
* **关键时间节点**：
  * **2026-12-02**：`N=30`（`00000`–`00029`）配对子集硬性止损验证线；
  * **2026-12-15**：中文大创申报书截稿（与主线共用核心框架及已完成 CelebA-HQ 批次实证）；
  * **2026-12-30**：ICME 2027（CCF-B，Multimedia Security, Privacy and Forensics 赛道，6 页双栏）截稿。
* **数据防幻觉铁律**：本蓝图内所有既有实测数字均严格引自 `pre_robustness_report.md`（`N=76`），所有尚未执行的实验指标一律保留 `TBD`，严禁任何下游写作或绘图环节虚构数值。

---

## 一、ARS 苏格拉底定稿洞察集（INSIGHT Collection）

### 1.1 核心贡献母本 `[INSIGHT: contribution_claim]`（扩散主轴 · 问题驱动定稿版）
> *(以下内容锚定“免训练扩散隐私保护”主路线，完全面向客观科学问题与内在优化矛盾立论，作为 ICME 2027 Introduction 贡献段与中文大创申报书“项目创新点”的唯一母本)*
>
> 1. **抽走这篇论文后，领域对核心问题的认知与解决会缺掉什么？**
>    - **失效机理维度（为什么高保真扩散保护在流形净化下会失守？）**：免训练扩散隐私保护为维持高视觉自然度，其逆去噪轨迹受反演潜码与结构先验强力锚定于**源身份流形吸引域**内。这一内在物理约束使未净化域优化出的源身份抵消高度依赖脆弱的流形外分量；一旦经外部流形净化拉回自然人脸流形，目标特征虽部分留存（制造冒充率 ISR 虚高假象），源身份特征却顺着吸引域剧烈回弹，引发去识别率（DSR）非对称崩塌。抽走本文，领域将继续被像素滤波下的高 ISR 掩盖这一真实身份泄露风险。
>    - **逆扩散优化维度（如何在紧迭代与单次大模型反传预算下守住多反制最坏底线？）**：要在不重训扩散主干、不牺牲面部感知保真且仅容许单次 UNet+VAE 反传的严苛约束下，把源身份推离真正压入抗净化的流形持续特征，逆扩散引导必须在每步极短内循环中同时应对未知强度的流形净化与几何有损退化。然而异构退化信道之间、以及隐私引导与强感知约束之间存在严重的收敛失衡与梯度互消。抽走本文，免训练扩散保护将缺乏一种在解码像素截面上动态聚焦最薄弱反制瓶颈、正交消解跨信道与感知梯度冲突以保障单图最坏情况隐私的引导机制。
> 2. **发表后，研究者与实践者会做出什么不同的决策？**
>    - **评测准则转向**：评估扩散式人脸隐私保护时，不再以 Clean 或常规像素滤波下的单一冒充率（ISR）论英雄，而是将**流形净化下的源身份抗回弹能力（DSR）与双达标率（ISR ∧ DSR，覆盖多 FAR 阈值）**确立为核心必测基准。
>    - **扩散引导设计转向**：面对未知图像净化与有损传输管线时，不再依赖易被简单信道劫持且与感知损失互消的静态多变换加权，而是转向在逆扩散解码截面联合**在线瓶颈权重自适应与跨信道/单向感知梯度冲突消解**，在不增加扩散骨干反传与显存开销的前提下实现单图鲁棒隐私保护。

### 1.2 全流程锁定核心洞察清单
* **`[INSIGHT: thesis_statement]`（核心论点与源码病因校准）**：核查 `DiffAIM/utils/attack_utils.py` 第 97 行证实，官方代码实际已包含未净化域源身份推离项（`score = target_sim - source_sim + 1`），但 `N=76` 实测仍在流形净化下发生 DSR 雪崩（黑盒 `IR152` 在 `FAR=0.01` 下 DSR 从 `80.26%` 跌至 `50.00% @ s=0.15` 与 `26.32% @ s=0.35`，`FAR=0.1` 下跌至 `9.21%`）。根本病因在于：逆扩散轨迹受精确反演潜码 $(x_{1:T}, z_{1:T})$、自注意力结构损失与高权重 Hinge-LPIPS（权重 `8.0`）锚定，天然处于源身份 $x_{\text{src}}$ 的流形吸引域内；仅在未净化域压制源相似度会走捷径依赖流形外脆弱纹理分量，一旦外部流形净化器投影回自然人脸流形即触发源特征剧烈回弹（`cos(x', src)` 从 `0.0679` 反弹至 `0.2297 > cos(x', tgt)=0.2193`）。在每步仅 $N_a=10$ 次迭代的紧预算下，唯有跨异构反制代理的单图在线鞍点博弈与梯度冲突消解，才能迫使源推离沉入流形持续特征。
* **`[INSIGHT: theoretical_boundary]`（三条理论声称安全红线）**：
  1. **原始侧（保护者 $\hat{x}_t$）**：承认潜空间与深度 FR 特征空间的非凸性，严格定性为**非凸-凹在线鞍点引导轨迹（Non-convex–Concave Online Saddle-Point Guided Trajectory）**，绝不越界宣称收敛至全局纳什均衡；
  2. **对偶侧（虚拟识别器 $q \in \Delta^M$）**：利用 $\langle q, \ell \rangle$ 关于 $q$ 的严格线性性，采用跨 40 个活跃逆去噪步热启动的 **Fixed-Share KL-MWU（$K=400, \gamma=0.05$）**，严格导出适配逆扩散非平稳噪声漂移的**对偶切换/动态无悔保证（Dual Switching No-Regret Guarantee）**，并对比证伪原版无记忆 Softmax 的 $\Omega(1)$ 常数遗憾缺口；
  3. **泛化侧（未知真实净化器）**：对架构异构的 SD v1.5 Img2Img、DiffPure 与两阶段 FacePurifier，严格表述为**由异构轻量单步潜空间与像素代理族支撑的经验最坏情况隐私表现（Empirical Worst-Case Privacy Performance）**，不宣称对任意未知变换具无条件数学下界。
* **`[INSIGHT: dual_margin_objective]`（双端饱和裕度与滞留图修复）**：采用 GAMAN 式非对称双端截断（$\tau_{\text{tgt}}=0.75, \tau_{\text{src}}=-0.05, \lambda_{\text{src}}=1.5$），阻断易攻破代理模型（如原版中 `cos(src)` 已被推至 `-0.3791` 的 `FaceNet`）抢占梯度预算，将梯度集中供给未达标模型（如 `MobileFace`）与反弹分支，同时将 $\ell_m$ 严格限制在紧致区间 $[-2.500, +0.825]$ 内；分支内代理软权重强制 `.detach()`，修复原版 `attack_utils.py` 跨步滞留计算图隐患。
* **`[INSIGHT: multiscale_proxy_operators]`（跨越池化尺度陷阱与反传对齐）**：$\mathcal{T}_1$ 保留原版轻量 `input_diversity` 并取消 `diversity=5` 重复循环；$\mathcal{T}_2/\mathcal{T}_3$ 复用常驻 `ldm.vae` 与 `ldm.unet`（临时绕过 `AttentionStore` Hook），在 `t ∈ [50, 75]` / `[100, 150]` 执行单步潜空间去噪（`no_grad` 前向 + 恒等 BPDA 直通）；$\mathcal{T}_4$ 保持中心偏置裁剪精确雅可比 + 可微 JPEG STE。
* **`[INSIGHT: single_vjp_code_contract]`（单次 VJP 反传与工程防错）**：循环外预缓存源/目标代理特征（单图省去 2,400 次冗余 FR 前向），在 `img_leaf` 截面逐分支 `retain_graph=False` 独立求导、固定种子随机序 PCGrad（分母加 $\varepsilon=10^{-8}$ 防饱和零梯度除零）、`lpips_eps=0.01` 死区感知单向半空间投影后，以单次 VJP 融合反传穿透 `vae.decode` 与 `ldm.unet`，严格对齐原版梯度上升符号（`+2.0 * semantic_loss - 0.1 * structural_loss`），24G 单卡全 `fp32` 安全运行。
* **`[INSIGHT: go_nogo_and_dual_deadline]`（配对止损与双死线解耦）**：12 月 2 日验证严格锁定 `00000`–`00029` 配对子集，优先零成本重算 `DiffAIM_30` 五列精确基线；同时考核 DSR、双达标率（ISR ∧ DSR）、`s=0.35` 特征反超扭转与 5×7 矩阵最坏列严格占优；12.15 大创与 12.30 ICME 按数据集批次与重型外部反制严格解耦。

---

## 二、实证动机锚点与跨文献精准切割矩阵

### 2.1 前置实证痛点基准（引自 `pre_robustness_report.md`，`N=76`，512×512，留出黑盒 `IR152`）

| 反制条件 | $\cos(x', \text{tgt}) \uparrow$ | $\cos(x', \text{src}) \downarrow$ | `FAR=0.01` (ISR / DSR / 双达标) | `FAR=0.1` (ISR / DSR / 双达标) | PSNR / SSIM vs `src` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **无处理 (No Defense)** | 0.3105 | 0.0679 | 92.11% / 80.26% / 75.00% | 100.00% / 59.21% / 59.21% | 26.07 dB / 0.7802 |
| **常规像素滤波（JPEG Q=30/50、0.5x 缩放+JPEG、模糊 $k=5$、噪声 $\sigma=10$）** | 0.3063–0.3093 | 0.0653–0.0687 | 90.79%–93.42% / 81.58%–84.21% / 76.32%–80.26% | 100.00% / 56.58%–61.84% / — | — |
| **SD v1.5 Img2Img (`strength=0.15`)** | 0.2759 | 0.1624 | 86.84% / **50.00%** / **46.05%** | 96.05% / **28.95%** / **27.63%** | 24.51 dB / 0.7101 |
| **SD v1.5 Img2Img (`strength=0.25`)** | 0.2489 | 0.2044 | 81.58% / **36.84%** / **27.63%** | 94.74% / **10.53%** / **10.53%** | 23.73 dB / 0.6799 |
| **SD v1.5 Img2Img (`strength=0.35`)** | 0.2193 | **0.2297** | 71.05% / **26.32%** / **18.42%** | 89.47% / **9.21%** / **9.21%** | 22.89 dB / 0.6522 |

> **关键机理注记**：`IR152` 验证阈值为 $\tau_{0.01}=0.1668$、$\tau_{0.1}=0.0946$。原版生成图在 `IR152` 上目标裕度充裕（`0.3105 - 0.1668 = +0.1437`），但源身份安全裕度极薄（`0.1668 - 0.0679 = 0.0989`，在 `FAR=0.1` 下仅 `0.0946 - 0.0679 = 0.0267`）；同时白盒代理间严重失衡（`FaceNet` Clean `cos(src) = -0.3791`，而 `MobileFace` 仅为 `+0.0374`，`s=0.35` 净化后 `MobileFace` 在 `FAR=0.1` 下 DSR 直接归零 `0.00%`）。

### 2.2 跨文献防撞车精准切割表（Related Work 强制执行口径）

| 邻近代表作 | 核心机制 | 本文明确差异化切割口径 |
| :--- | :--- | :--- |
| **DiffAIM** (Wang et al., ACM MM 2025) | Edit-Friendly DDPM 反演 + 截断步内循环引导 + 无记忆代理 Softmax 加权 | **主赛道直接底座**：揭示其强反演锚定在流形净化下诱发的 DSR 非对称崩塌机理；在 `img_leaf` 解码截面建立跨反制在线瓶颈追踪、双端裕度抗回弹效用与跨信道/单向感知梯度消解机制。 |
| **WDP** (Salar et al., CVPR 2025) | 微调无条件文本嵌入以削弱扩散生成期**内部**去噪衰减 | WDP 聚焦扩散生成期内部扰动保持；本文解决出图后**未知外部流形净化器与复合有损信道**诱发的源身份回弹，采用极轻量单步潜空间代理（无多步采样与重训），并在评测阶段通过完全异构的 DiffPure / FacePurifier 验证跨架构泛化。 |
| **DiffPrivate** (Le & Carlsson, PoPETs 2025) / **MIRAGE** (ECCV 2026) | DiffAE 潜码编辑伴生抗 DiffPure / 非扩散前馈网络 DWT 频域抗 JPEG | 本文不依赖重训编码器或小波频域解耦，在免训练逆扩散引导内部直接消解多强度流形净化与几何压缩的梯度拮抗。 |
| **Wang et al.** (NeurIPS 2021) + **PCGrad** (Yu et al., NeurIPS 2020) | 像素域 $L_p$ 多变换单纯形极小极大攻击；多任务梯度冲突投影 | **优化方法溯源切割**：将其从无结构锚定的像素 $L_p$ 域拓展至受强感知与自注意力锚定的非凸潜扩散逆轨迹，提出 **VAE 叶节点单次 VJP 反传拆分**、**跨步 Fixed-Share 非平稳适配** 与 **死区感知单向 Hinge-LPIPS 半空间投影**。 |
| **AIP** (Oh et al., ICCV 2017) | 早期像素噪声与反制策略的离线支付矩阵混合均衡求解 | **早年跨样本期望基线**：仅在 Related Work 末段与表 1 离线均衡基线 $v^*$ 中简要对照，指出跨样本随机抽签无法阻止确定性净化下的单图源身份回弹，绝不将其作为立项主靶。 |

---

## 三、最终锁定的核心数学公式体系（Final Mathematical Specification）

设总扩散步数为 $T = 100$，跳过前 `skip = 60` 步，仅在后期身份敏感截断区间 $t \in \mathcal{T}_{\text{trunc}}$（共 $T_{\text{act}} = 40$ 个活跃逆去噪步）执行对抗引导，每个时间步包含 $N_a = 10$ 次内循环迭代。定义全局在线博弈步指标 $s \in \{1, 2, \dots, K\}$，$K = T_{\text{act}} \times N_a = 400$。

在第 $t$ 步第 $k$ 次内迭代（对应全局步 $s$），由当前潜变量 $\hat{x}_t^{(k)}$ 经单次 U-Net 前向预测干净潜码 $\hat{x}_0^{t,(k)}$，再经 VAE 解码器 $\mathcal{D}$ 得到像素空间预测图（注意：原版 `vae.decode` 输出未做范围裁剪，构造 `img_leaf` 或送入各分支前必须显式执行 `.clamp(-1.0, 1.0)`，确保值域严格为 $[-1, 1]$）：
$$I_t^{(k)} = \operatorname{clamp}_{[-1, 1]}\!\left(\mathcal{D}\!\left(\frac{1}{0.18215}\,\hat{x}_0^{t,(k)}\right)\right) \in [-1, 1]^{1 \times 3 \times H \times W}, \qquad H = W = 512$$
定义计算图剥离像素叶节点 $I_{\text{leaf}} = \operatorname{sg}\!\big(I_t^{(k)}\big)$（开启梯度追踪 `requires_grad=True`），其中 $\operatorname{sg}(\cdot)$ 表示停止梯度算子（PyTorch `.detach()`）。

### 3.1 非对称双端饱和裕度分支效用 $\ell_m(I_{\text{leaf}})$

设白盒代理人脸识别模型集合为 $\{f_i\}_{i=1}^{N_{\text{sur}}}$（留出 `IR152` 时 $N_{\text{sur}}=3$，即 `IRSE50`、`FaceNet`、`MobileFace`），$R_i(\cdot)$ 为模型对应的自适应池化层（`FaceNet` 为 $160 \times 160$，其余为 $112 \times 112$）。在进入时间步循环前，一次性预缓存源图与目标图的归一化特征 $\bar{e}_i^{\text{src}} = \frac{f_i(R_i(I_{\text{src}}))}{\|f_i(R_i(I_{\text{src}}))\|_2}$、$\bar{e}_i^{\text{tgt}} = \frac{f_i(R_i(I_{\text{tgt}}))}{\|f_i(R_i(I_{\text{tgt}}))\|_2}$。

对第 $m \in \{1, \dots, M\}$（$M=4$）个反制代理分支 $\mathcal{T}_m(\cdot)$，记分支变换后的第 $i$ 个代理归一化特征为 $\hat{e}_{m,i}^{(s)} = \frac{f_i(R_i(\mathcal{T}_m(I_{\text{leaf}})))}{\|f_i(R_i(\mathcal{T}_m(I_{\text{leaf}})))\|_2}$，余弦相似度为 $c_{m,i}^{\text{tgt}} = \langle \hat{e}_{m,i}^{(s)}, \bar{e}_i^{\text{tgt}} \rangle$、$c_{m,i}^{\text{src}} = \langle \hat{e}_{m,i}^{(s)}, \bar{e}_i^{\text{src}} \rangle$。定义**非对称双端饱和裕度分支效用**（保护者最大化该效用）：
$$\ell_m\!\left(I_{\text{leaf}}\right) = \sum_{i=1}^{N_{\text{sur}}} w_{m,i}^{(s)} \left[ \min\!\big(c_{m,i}^{\text{tgt}},\, \tau_{\text{tgt}}\big) - \lambda_{\text{src}} \max\!\big(c_{m,i}^{\text{src}},\, \tau_{\text{src}}\big) \right]$$

* **锁定超参数与代理权重分离**：
  * 源身份抗回弹推离权重：$\lambda_{\text{src}} = 1.5$（30 图验证预留微调集合 $\{1.2, 1.5\}$）；
  * 目标上饱和裕度：$\tau_{\text{tgt}} = 0.75$（防止过度拉近目标引发五官伪影）；
  * 源身份下饱和裕度：$\tau_{\text{src}} = -0.05$（低于全部 4 个 FR 模型在 `FAR=0.1` 下的阈值 `0.0946~0.2566` 且保有 $>0.14$ 安全缓冲；一旦压过 `-0.05` 即释放梯度预算给尚未达标的代理与分支）；
  * 分支内代理软权重（带强制停止梯度，修复原版跨步计算图滞留）：
    $$s_{m,i}^{\text{raw}} = \operatorname{sg}\!\big(c_{m,i}^{\text{tgt}} - c_{m,i}^{\text{src}} + 1\big), \qquad w_{m,i}^{(s)} = \operatorname{sg}\!\left(\frac{\exp\!\big(1 - s_{m,i}^{\text{raw}}\big)}{\sum_{j=1}^{N_{\text{sur}}} \exp\!\big(1 - s_{m,j}^{\text{raw}}\big)}\right)$$
* **严格有界性**：因 $c_{m,i}^{\text{tgt}}, c_{m,i}^{\text{src}} \in [-1, 1]$ 且 $\sum_{i} w_{m,i}^{(s)} = 1$，对任意输入恒有：
  $$\ell_m\!\left(I_{\text{leaf}}\right) \in \big[-(1 + \lambda_{\text{src}}),\, \tau_{\text{tgt}} - \lambda_{\text{src}}\tau_{\text{src}}\big] = [-2.500,\, +0.825], \qquad B \triangleq \sup |\ell_m| = 2.500$$

### 3.2 $M=4$ 架构异构纯 GPU 张量反制代理族 $\mathcal{M}_{\text{proxy}}$

所有分支算子严格遵循外部值域契约 $\mathcal{T}_m: [-1, 1]^{1\times 3\times 512\times 512} \to [-1, 1]^{1\times 3\times 512\times 512}$。凡内部涉及 `[0, 1]` 或 `[0, 255]` 空间的子算子，必须显式执行 `u = ((I + 1.0) * 0.5).clamp(0.0, 1.0)` 与输出还原 `I_out = (u_out * 2.0 - 1.0).clamp(-1.0, 1.0)`：

1. **$\mathcal{T}_1$（Clean 锚点分支，保留原版轻量 `input_diversity`）**：
   $$\mathcal{T}_1(I) = \operatorname{InputDiversity}(I)$$
   保留原版轻量 `input_diversity`（不再改为纯恒等映射），以守住 Clean 黑盒迁移率；同时取消原版 `diversity=5` 重复采样循环，单步总 FR 前向次数由原版 $3 \times 5 = 15$ 次降至 $3 \times 4 = 12$ 次（降低 $20\%$）。
2. **$\mathcal{T}_2$（轻度流形净化代理，单步潜空间 UNet 去噪，精准对标 `SD s=0.15`，恒等 BPDA）**：
   复用常驻 `ldm.vae` 与 `ldm.unet`（空提示、无 CFG），前向在 `torch.no_grad()` 下执行单步潜空间去噪 $\mathcal{P}_{\text{light}}(I)$：`vae.encode` 编码至潜空间 $\to$ 按 DDPM 调度器加噪至随机时间步 $t_{\text{proxy}} \sim \mathcal{U}[50, 75]$ $\to$ 单步 `unet` 预测噪声并一步还原 $\hat{x}_0$ $\to$ `vae.decode` 解码并显式 `clamp(-1, 1)`。反向采用恒等直通估计器（BPDA）：
   $$\mathcal{T}_2(I) = I + \operatorname{sg}\!\Big(\mathcal{P}_{\text{light}}(I) - I\Big)$$
3. **$\mathcal{T}_3$（重度流形净化代理，单步潜空间 UNet 去噪，精准对标 `SD s=0.25~0.35`，恒等 BPDA）**：
   与 $\mathcal{T}_2$ 同构（复用 `ldm.vae` 与 `ldm.unet`，空提示、无 CFG，`torch.no_grad()` 前向 + 恒等 BPDA 反向直通），将随机时间步采样区间调整为 $t_{\text{proxy}} \sim \mathcal{U}[100, 150]$，执行单步 `unet` 噪声预测、一步还原 $\hat{x}_0$ 与 `vae.decode` 后显式 `clamp(-1, 1)`：
   $$\mathcal{T}_3(I) = I + \operatorname{sg}\!\Big(\mathcal{P}_{\text{heavy}}(I) - I\Big)$$
   > **强制工程约束**：在调用 `ldm.unet` 执行 $\mathcal{T}_2 / \mathcal{T}_3$ 前向时，**必须临时关闭/绕过 `AttentionStore` Hook**，严防污染主干的 `semantic_loss` 与 `structural_loss`。
4. **$\mathcal{T}_4$（中心偏置几何重采样 + 可微强 JPEG 分支，精确几何雅可比 + 量化 STE）**：
   * *几何变换（保留解析雅可比）*：采样缩放率 $\alpha \sim \mathcal{U}[0.85, 0.95]$，裁剪窗口尺寸 $L = \lfloor \alpha \cdot 512 \rfloor$，中心偏置起点 $\Delta_y, \Delta_x$ 从截断中心区间 $[\lfloor 0.25(512-L)\rfloor,\, \lceil 0.75(512-L)\rceil]$ 采样以严防 $112 \times 112$ 人脸五官对齐崩溃，经 `F.interpolate(..., size=(512, 512), mode='bilinear', align_corners=False)` 重采样（**保留精确空间转置梯度，严禁使用恒等 BPDA**）；
   * *可微 JPEG（仅量化节点 STE）*：映射至 `[0, 255]` YCbCr $8 \times 8$ DCT 块，采样质量因子 $\text{QF} \sim \mathcal{U}[25, 50]$，对除以量化表后的系数 $z$ 施加直通舍入 $\hat{z} = z + \operatorname{sg}(\operatorname{round}(z) - z)$，经逆量化、IDCT 还原回 `[-1, 1]` 并 `clamp(-1, 1)`。

### 3.3 跨时间步热启动 Fixed-Share KL-MWU 对偶更新与无悔命题

虚拟识别器在单纯形 $\Delta^M = \{q \in \mathbb{R}_+^M : \sum_{m=1}^M q_m = 1\}$ 上最小化保护者加权效用。仅在截断起点 $s=0$（即 $t = t_s, k=0$）初始化均匀分布 $q^{(0)} = (\frac{1}{M}, \dots, \frac{1}{M})$；对后续每一步 $s = 1, \dots, K$（跨时间步继承状态，不重置）：
$$\tilde{q}_m^{(s)} = \frac{q_m^{(s-1)} \exp\!\Big(-\eta_q \, \operatorname{sg}\!\big(\ell_m(I_{\text{leaf}}^{(s)})\big)\Big)}{\sum_{l=1}^{M} q_l^{(s-1)} \exp\!\Big(-\eta_q \, \operatorname{sg}\!\big(\ell_l(I_{\text{leaf}}^{(s)})\big)\Big)}, \qquad q_m^{(s)} = (1 - \gamma)\tilde{q}_m^{(s)} + \frac{\gamma}{M}$$
* **锁定参数**：单纯形探索共享率 $\gamma = 0.05$（确保任意分支恒有 $q_m^{(s)} \ge \frac{\gamma}{M} = 0.0125$ 下界，适配逆扩散从高噪粗结构步向低噪细纹理步的非平稳瓶颈漂移）；默认对偶步长 $\eta_q = 0.10$（防止 1 个时间步内塌缩成纯 $\mathcal{T}_3$；30 图验证强制记录每步 $q^{(s)}$ 与香农熵 $H(q^{(s)}) = -\sum_{m=1}^M q_m^{(s)} \ln q_m^{(s)}$，临界区微调网格为 $\eta_q \in \{0.05, 0.10, 0.20\}$）。

> **Proposition 1（对偶侧非平稳切换无悔保证，供论文 Sec. 3.3 使用）**：
> 设分支效用序列 $\{\ell^{(s)}\}_{s=1}^K$ 满足 $\|\ell^{(s)}\|_\infty \le B$（由式 3.1 严格保证 $B = 2.5$），无论原始侧潜变量序列 $\{\hat{x}^{(s)}\}_{s=1}^K$ 由何种非凸映射、BPDA 代理或梯度投影生成，目标函数 $q \mapsto \langle q, \ell^{(s)} \rangle$ 在 $\Delta^M$ 上严格线性。对任意允许至多 $S$ 次瓶颈反制切换的比较专家序列 $\{m_s^*\}_{s=1}^K$，Fixed-Share KL-MWU 产生的在线对偶分布序列 $\{q^{(s)}\}_{s=1}^K$ 满足动态切换遗憾上界：
> $$\frac{1}{K}\sum_{s=1}^{K} \big\langle q^{(s)}, \ell^{(s)} \big\rangle - \frac{1}{K}\sum_{s=1}^{K} \ell_{m_s^*}^{(s)} \le \frac{(S+1)\ln M + (K-1) H_b(\gamma_{\text{eff}})}{\eta_q K} + \frac{\eta_q B^2}{2} = \mathcal{O}\!\left(B\sqrt{\frac{(S+1)\ln M}{K}}\right)$$
> 特别地，对静态最坏反制分支（$S=0, \gamma \to 0, K=400, M=4$），平均对偶遗憾以 $\mathcal{O}(\sqrt{\ln 4 / 400})$ 次线性收敛至代理族最坏包络 $\min_{m \in \{1,\dots,M\}} \frac{1}{K}\sum_{s=1}^K \ell_m^{(s)}$；而每步重置锚点的无记忆香农熵正则（如原版 DiffAIM 式加权）等价于常数步长静态 Softmax，存在无法随 $K$ 消除的 $\Omega(1)$ 近似缺口。
> *(注：理论界严格表述与对比口径待 12 月中旬论文成稿前按修订后的 η_q 与 γ 降调统一，不阻塞当前编码)*

### 3.4 像素域跨反制 PCGrad、死区感知单向 LPIPS 投影与单次 VJP 反传

1. **逐分支像素梯度独立提取**：
   对 $m = 1, \dots, 4$，分别求 $g_m = \nabla_{I_{\text{leaf}}} \ell_m(I_{\text{leaf}})$（`retain_graph=False` 即刻释放该分支 FR 激活图）。
2. **固定种子随机序跨反制 PCGrad**：
   由确定性局部随机种子 `perm_seed = base_seed + img_idx * 1000 + s` 生成排列 $\pi_s$。对每个分支 $m$，初始化 $\tilde{g}_m \leftarrow g_m$，依次按 $n \in \pi_s(\{1,\dots,M\}\setminus\{m\})$ 检查内积；若 $\langle \tilde{g}_m, g_n \rangle < 0$，执行正交半空间投影（分母强制加 $\varepsilon = 10^{-8}$ 防双端饱和零梯度除零）：
   $$\tilde{g}_m \leftarrow \tilde{g}_m - \frac{\langle \tilde{g}_m, g_n \rangle}{\|g_n\|_2^2 + \varepsilon} g_n \qquad (\varepsilon = 10^{-8})$$
   随后按当前在线对手分布合成像素攻击上升方向：
   $$g_{\text{atk}} = \sum_{m=1}^{M} q_m^{(s)} \tilde{g}_m$$
3. **死区感知的单向 Hinge-LPIPS 半空间投影**：
   计算感知距离 $d_{\text{lpips}} = \operatorname{LPIPS}_{\text{alex}}(I_{\text{leaf}}, I_{\text{src}})$，死区阈值 $\epsilon_{\text{lpips}} = 0.01$：
   * 若 $d_{\text{lpips}} \le \epsilon_{\text{lpips}}$（位于无惩罚死区）：不触发投影，令 $g_{\text{lpips}} = \mathbf{0}$，$g_{\text{atk}}' = g_{\text{atk}}$，$g_{\text{img}} = \lambda_{\text{id}} g_{\text{atk}}$；
   * 若 $d_{\text{lpips}} > \epsilon_{\text{lpips}}$：求保真上升梯度 $g_{\text{lpips}} = -\nabla_{I_{\text{leaf}}} d_{\text{lpips}}$；仅当 $\langle g_{\text{atk}}, g_{\text{lpips}} \rangle < 0$ 时单向剔除破坏画质的分量：
     $$g_{\text{atk}}' = g_{\text{atk}} - \frac{\langle g_{\text{atk}}, g_{\text{lpips}} \rangle}{\|g_{\text{lpips}}\|_2^2 + \varepsilon} g_{\text{lpips}}, \qquad g_{\text{img}} = \lambda_{\text{id}} g_{\text{atk}}' + \lambda_{\text{lpips}} g_{\text{lpips}}$$
     （若 $\langle g_{\text{atk}}, g_{\text{lpips}} \rangle \ge 0$，则 $g_{\text{atk}}' = g_{\text{atk}}$）。其中 $\lambda_{\text{id}} = 1.0, \lambda_{\text{lpips}} = 8.0$ 与原版 `config.py` 完全一致。
4. **单次 VJP 穿透 VAE + U-Net 链式反传与潜空间更新**：
   结合 `AttentionStore` 在同一次 U-Net 前向中捕获的语义发散损失 $\mathcal{L}_{\text{sem}} = 1 - \cos(\phi_{\text{mid}}(x_{t,\text{benign}}), \phi_{\text{mid}}(\hat{x}_t))$ 与自注意力结构保持损失 $\mathcal{L}_{\text{struct}} = \operatorname{MSE}(A_{\text{self}}^{\text{benign}}, A_{\text{self}}^{\text{adv}})$，构造潜空间代理标量目标（**正负号与 `main.py` 第 122–125 行梯度上升方向严格一致**）：
   $$\mathcal{J}_{\text{latent}}\!\left(\hat{x}_t^{(k)}\right) = \Big\langle I_t^{(k)},\, \operatorname{sg}(g_{\text{img}}) \Big\rangle + \lambda_{\text{sem}} \mathcal{L}_{\text{sem}} - \lambda_{\text{struct}} \mathcal{L}_{\text{struct}} \qquad (\lambda_{\text{sem}}=2.0,\; \lambda_{\text{struct}}=0.1)$$
   执行**严格单次**反向传播获取潜空间梯度并完成带 $\ell_\infty$ 球约束的梯度上升：
   $$g_{\hat{x}} = \nabla_{\hat{x}_t^{(k)}} \mathcal{J}_{\text{latent}}\!\left(\hat{x}_t^{(k)}\right), \qquad \hat{x}_t^{(k+1)} = \operatorname{Proj}_{\mathcal{B}_\infty(x_{t,\text{ori}},\, \epsilon)}\!\Big(\hat{x}_t^{(k)} + \alpha_{\text{step}} \cdot g_{\hat{x}}\Big)$$
   其中 $\alpha_{\text{step}} = 3.0, \epsilon = 0.05$；此处 $x_{t,\text{ori}}$ 为**当前时间步开始时、已携带前序时间步累计扰动的潜码**（而非干净反演潜码 `xTs`），$\epsilon$ 球每步以该值重新定心，避免实现偏差。内循环 $N_a=10$ 步结束后按原版残差转移规则推进至下一逆去噪步：$\hat{x}_{t-1} = x_{t-1,\text{ori}} + (\hat{x}_t^{(N_a)} - x_{t,\text{ori}})$。

---

## 四、DiffAIM 源码级改造接口契约与 24G 显存预算

### 4.1 源码文件级修改清单（供 `ccf-research-engineer` 直接落地）

| 目标文件 | 改造动作与精确位置 | 工程防错强制检查项 |
| :--- | :--- | :--- |
| `DiffAIM/config.py` | 新增命令行参数：`--mode`（`diffaim` / `pure_t1`..`pure_t4` / `static_all` / `saddlegame`）、`--lambda_src`（默认 `1.5`）、`--tau_tgt`（`0.75`）、`--tau_src`（`-0.05`）、`--eta_q`（`0.10`）、`--gamma_fs`（`0.05`）、`--seed`（`42`）、`--log_q_path`。保留全部原版默认权重不变。 | 确保 `--mode diffaim` 时同配置下统计口径一致。 |
| `DiffAIM/utils/proxy_channels.py` *(新建)* | 封装反制代理算子 `T1_Clean`（保留轻量 `input_diversity`）、`T2_LightPurifyBPDA`（单步潜空间去噪，$t_{\text{proxy}} \sim \mathcal{U}[50, 75]$）、`T3_HeavyPurifyBPDA`（单步潜空间去噪，$t_{\text{proxy}} \sim \mathcal{U}[100, 150]$）、`T4_GeomJpegSTE`（统一输入输出 `[-1, 1]`，`[1, 3, 512, 512]`）。 | 单元测试验证：① 四分支输出严格落在 `[-1.0, 1.0]` 无 `NaN/Inf`；② `T2/T3` 反向梯度对输入等于恒等映射，且调用 `ldm.unet` 前向时临时关闭/绕过 `AttentionStore` Hook 不污染主干注意力缓存；③ `T4` 反向梯度非恒等且具备空间重采样转置特性。 |
| `DiffAIM/utils/saddle_game.py` *(新建)* | 实现：① `precompute_fr_anchors()` 预缓存源/目标归一化特征；② `compute_branch_utility_and_grad()` 逐分支独立求 $\ell_m$ 与 $g_m$（`retain_graph=False`，内部 $w_{m,i}$ 强制 `.detach()`）；③ `FixedShareMWU` 状态类；④ `pcgrad_aggregate()`（带固定种子排列与 $\varepsilon=10^{-8}$）；⑤ `one_way_lpips_project()`（带 `lpips_eps=0.01` 死区判断）。 | 单元测试传入全零梯度分支 `g_m = 0`，确认 `pcgrad_aggregate` 与 `one_way_lpips_project` 输出有限且无除零异常。 |
| `DiffAIM/main.py` | ① 第 54 行反演前调用 `precompute_fr_anchors()` 并初始化 `mwu = FixedShareMWU(M=4, eta_q=args.eta_q, gamma=args.gamma_fs)`；② 第 98 行原版 `img = ldm.vae.decode(...)` 输出未做范围裁剪，构造 `img_leaf` 或送入各分支前必须显式执行 `.clamp(-1.0, 1.0)`，再构造 `img_leaf = img.detach().requires_grad_(True)`；③ 替换第 100–127 行为 `g_img` 计算与 `J_latent = (img * g_img.detach()).sum() + semantic_loss * args.semantic_loss_weight - structural_loss * args.structural_loss_weight`，单次调用 `torch.autograd.grad(J_latent, xt_adv)[0]`；④ 每步将 $q^{(s)}$、$H(q^{(s)})$、$\ell_{1..4}^{(s)}$ 写入 JSONL 日志。 | **二次符号核查**：确认 `semantic_loss` 前为 **`+`**（最大化特征发散）、`structural_loss` 前为 **`-`**（最小化自注意力 MSE），与 `main.py` 第 123–124 行及第 129 行 `+ xt_adv.grad * args.step_size` 严格同向！ |

### 4.2 512×512 单卡 24G 显存与耗时预算账本

* **峰值显存拆解（全 `fp32`，无需开启拖慢速度的 Gradient Checkpointing）**：
  * 模型常驻权重：SD v1.5（UNet + VAE + TextEncoder）+ 3 个白盒 FR + LPIPS(Alex) $\approx 5.2\,\text{GB}$；
  * 单次 UNet（`batch=2`，含 `AttentionStore` $\le 32^2$ 注意力图）+ 单次 VAE Decode（`batch=1`，`512×512`）前向激活图 $\approx 8.5\text{--}10.5\,\text{GB}$；
  * `img_leaf` 下游峰值：逐分支串行求导且 `retain_graph=False`，同一时刻仅驻留 **1 个分支** 的 3 个输入尺寸为 `112×112`/`160×160` 的轻量 FR 激活图（`< 0.4 GB`），4 个像素梯度张量缓存仅 $4 \times 3 \times 512^2 \times 4\,\text{B} \approx 12.6\,\text{MB}$；
  * **预计总峰值显存**：**`14.5 ~ 16.8 GB` < `24.0 GB`**（低于原版同时挂载 15 路 FR 激活图的显存占用）。
* **单图推理耗时拆解与实测口径**：
  * 主干带梯度 UNet + VAE 反传次数与原版 **100% 相同（均为 400 次）**；
  * FR 模型前向总次数：原版为 $400 \times (3 \times 5 + 3 \times 2\text{ [未缓存 src/tgt]}) = 8,400$ 次；本文预缓存后仅为 $6 + 400 \times (3 \times 4) = 4,806$ 次（**净减少 42.8% FR 前向**）；
  * **换代理后的增量前向与排期联动**：因 $\mathcal{T}_2/\mathcal{T}_3$ 改为 `torch.no_grad()` 单步 UNet+VAE 代理，每次内迭代新增 2 次无梯度潜空间前向，实际单图耗时 $t$ 与峰值显存以 30 图验证实测为准；拿到实测 $t$ 后再最终敲定 Stage 2 主集规模（200 张或 500 张，或表 1/3 用子集、表 2 主对比跑 500 张）。

---

## 五、12 月 2 日 30 图生死验证协议与三张核心表设计

### 5.1 前置必做动作：零成本锁定 `DiffAIM_30` 精确配对基线
在运行任何新生成实验前，必须先用现有评测脚本从本地已生成的 76 张原版图像中切片 **`00000`–`00029`（`N=30`，目标图 `085807.jpg`，净化种子 `seed = 42 + idx`）**，精确算出 `DiffAIM_30` 在 5 个标准反制列（`Clean`、`SD Img2Img s=0.15`、`s=0.25`、`s=0.35`、`0.85x Crop+Resize + JPEG Q=30`）上的留出黑盒 `IR152`（`FAR=0.01` 与 `FAR=0.1`）ISR、DSR、双达标率（同一张图同时满足 $\cos(x', \text{tgt}) > \tau$ 且 $\cos(x', \text{src}) \le \tau$）与 PSNR/SSIM/LPIPS，严禁拿 `N=76` 均值与 `N=30` 新结果跨口径混比。

### 5.2 12 月 2 日四条硬性通关判据（`N=30`，留出黑盒 `IR152 @ FAR=0.01`）

同时满足以下 4 条即宣告验证通过，12 月 3 日直接冻结超参进入全量跑数：
1. **Clean 迁移与无伪影底线**：
   * Clean `ISR >= 86.7%`（$\ge 26/30$），Clean **双达标率 $\ge \text{DiffAIM}_{30} - 3.34\%$**（至多波动 1 张图）；
   * Clean 视觉保真度均值满足 **`PSNR >= 25.0 dB`、`SSIM >= 0.75`、`LPIPS(Alex) <= 0.055`**，逐图目视检查无局部色斑或五官畸变。
2. **三档流形净化实质性逆转崩塌**：
   * 在 `s = 0.15`、`s = 0.25`、`s = 0.35` 三档净化下，黑盒 `IR152` 的 **DSR 较配对 `DiffAIM_30` 绝对提升均 $\ge +15.0\%$**（至少多救回 $5/30$ 张图）；
   * 三档净化下的 **双达标率（ISR ∧ DSR）较配对 `DiffAIM_30` 绝对提升均 $\ge +13.3\%$**（至少净增 $4/30$ 张图，杜绝以毁损目标特征换取虚假高 DSR）；
   * 在 `s = 0.35` 下扭转相似度倒挂：30 张样本均值满足 **$\overline{\cos}(x', \text{tgt}) > \overline{\cos}(x', \text{src})$**。
3. **5×7 迷你博弈矩阵最坏列占优**：
   * 在全部 5 个评测反制列上，`SaddleGame-DiffAIM` 的**最坏列双达标率 $\min_c \text{Dual}(\cdot, c)$ 与最坏列 DSR $\min_c \text{DSR}(\cdot, c)$** 不低于全部对手（原版 `DiffAIM`、4 个单分支纯策略 `Pure-T1`..`Pure-T4`、静态均权 `/All` [固定 $q_m=1/4$，无 MWU、无 PCGrad] 以及 `scipy.optimize.linprog` 在纯策略子矩阵上求得的离线混合纳什均衡值 $v^*$），且最坏列至少高出 1 张图（+3.33%）。
4. **分级止损响应预案**：
   * *全通* $\to$ 立即冻结配置启动 CelebA-HQ 500 张批量生成；
   * *画质达标但净化涨点处于 `+8%~+14%` 临界区（或 `q` 过早单峰饱和）* $\to$ 不切换底座，在预留微网格（$\lambda_{\text{src}} \in \{1.2, 1.5\} \times \eta_q \in \{0.05, 0.10, 0.20\}$）做 12 小时定点校准；
   * *出现不可修复面部伪影（`PSNR < 24.0 dB` 且调小 `eps` 无效）* $\to$ 留在 DiffAIM 上缩小方案（如保留双端裕度 + 静态均权，或精简代理分支）。

### 5.3 论文三张核心实验表锁定结构（未跑数据统一标 `TBD`）

* **表 1：博弈收益矩阵与单图极小极大下界验证（留出黑盒 `IR152`，汇报 `DSR / 双达标率`）**
  * **行（8 行）**：① `DiffAIM`（原版基线）；② `Pure-T1`（Clean + 双端裕度 DSR）；③ `Pure-T2`（轻度净化特化）；④ `Pure-T3`（重度净化特化）；⑤ `Pure-T4`（几何+JPEG 特化）；⑥ `Static-All`（均权无博弈无投影）；⑦ `Offline-LP Equilibrium (v*)`（ICCV 2017 AIP 范式强基线）；⑧ **`SaddleGame-DiffAIM (Ours)`**。*(注：若版面紧凑可将 `Pure-T2/T3` 合并展示或保持 8 行精简排版)*
  * **列（6 列 + 最坏列）**：`Clean` | `SD Img2Img (s=0.15)` | `SD Img2Img (s=0.25)` | `SD Img2Img (s=0.35)` | `DiffPure / FacePurifier` *(ICME 终稿补齐)* | `Composite (Crop+JPEG Q=30)` | **`Worst-Case Min` ↑**。
* **表 2：跨 4 黑盒 FR 模型鲁棒性、视觉保真度与推理开销主对比（CelebA-HQ 500 张 + FFHQ 200 张）**
  * **对比基线**：传统/GAN 代表基线（如 `AMT-GAN` 或 `TIP-IM`）、`DiffProtect`、`WDP`、`DiffAIM`、**`SaddleGame-DiffAIM (Ours)`**。
  * **评测维度**：4 个留出/跨架构黑盒模型（`IR152`、`IRSE50`、`FaceNet`、`MobileFace`）在 `Clean`、流形净化与复合退化下的 `ISR / DSR / 双达标率`（主报 `FAR=0.01`，核心净化列附 `FAR=0.1`）+ `PSNR / SSIM / LPIPS / FID` + **同硬件单图耗时（`s/img`）与峰值显存（`GB`）**。
* **表 3：核心组件消融实验（CelebA-HQ 子集，留出黑盒 `IR152`）**
  1. `Baseline (Original DiffAIM)`（已有 `N=76` 锚点，配对子集重算 `TBD`）
  2. **`DiffAIM + Larger λ_src=1.5 (Clean-only)`** *(第 1 轮专门锁定的防审稿人质疑对照：证实仅在 Clean 域加大源推离权重无法阻止流形净化回弹)*
  3. `+ Dual-Side Margin Utility (Static Uniform 1/4, w/o MWU, w/o PCGrad)`
  4. `+ Cross-Step Fixed-Share KL-MWU (w/o PCGrad, w/o LPIPS-Proj)`
  5. `+ Cross-Branch PCGrad (w/o One-Way LPIPS-Proj)`
  6. **`Full SaddleGame-DiffAIM (MWU + PCGrad + One-Way LPIPS-Proj)`**

---

## 六、ICME 2027（6 页双栏）章节论证蓝图与审稿压力测试台账

### 6.1 章节篇幅分配、核心论点与抗辩链（Chapter Plan）

| 章节与目标篇幅 | 核心论点（Core Argument） | 支撑证据映射（Supporting Evidence） | 预设审稿人挑战与正文防御口径（Counter-Argument & Response） | 论证强度 |
| :--- | :--- | :--- | :--- | :---: |
| **Sec. 1 Introduction**<br>标准：`1.00 页`<br>*(约 700–800 词 + 图 1)* | 现有扩散隐私保护被像素级滤波下的高 ISR 掩盖了致命盲区：外部扩散流形净化会触发源身份向反演锚点剧烈回弹（DSR 雪崩）；必须将保护建模为逆扩散步内的单图在线鞍点博弈。 | • `N=76` 实测数据对比（像素滤波 ISR `>90%` vs. `s=0.35` 下 DSR `26.32%`、`cos(src)>cos(tgt)`）<br>• **图 1（右栏顶动机图）**：直观展示流形锚点非对称回弹与双指标背离 | **挑战**：“这只是需要更强的数据增广（EOT）而已。”<br>**防御**：第 3 段直接点明短内循环（$N_a=10$）与强感知约束下静态 EOT（`/All`）因简单分支主导与梯度互消而失效，引出在线无悔分配与投影的必要性。 | **Strong** |
| **Sec. 2 Related Work**<br>标准：`0.75 页`<br>*(紧缩兜底：`0.55 页`)* | 以“扩散式人脸隐私保护与流形净化鲁棒性”为唯一主轴，辅以“多变换鲁棒引导与梯度冲突消解”优化溯源，自然导出逆扩散步内最坏情况引导问题。 | • 2.2 节主次分明的切割表（主轴聚焦 `DiffAIM`、`WDP`、`DiffPrivate/MIRAGE`；末段简要溯源 `Wang 2021 + PCGrad` 与离线 `AIP`） | **挑战**：“与现有抗净化扩散保护或多变换优化有何本质不同？”<br>**防御**：明确区分“生成期内部衰减 vs. 出图后外部流形净化源回弹”，以及“无锚点像素 $L_p$ 优化 vs. 潜扩散 `img_leaf` 单次 VJP 拆分 + 单向感知保护”。 | **Strong** |
| **Sec. 3 Methodology**<br>标准：`1.75 页`<br>*(含通栏图 2 + 命题 1)* | 通过 `img_leaf` 叶节点拆分，在不增加大模型反传次数的前提下，联合双端裕度抗回弹效用、单步潜空间 BPDA 代理、跨步 Fixed-Share MWU 与像素截面梯度手术，实现单图最坏情况保护。 | • 式 3.1–3.4 完整闭环推导<br>• **图 2（通栏架构图）**：单次 UNet+VAE 管线与 `img_leaf` 四分支在线博弈拓扑<br>• **Proposition 1**：Fixed-Share 切换无悔界 vs. 无记忆 Softmax $\Omega(1)$ 缺口 | **挑战 1**：“非凸网络 + BPDA 下凭什么叫鞍点/无悔？” $\to$ 严格恪守三条理论红线，仅在对偶单纯形上声称精确无悔。<br>**挑战 2**：“为何不采用多步真实扩散采样做生成期代理，以及如何防同源过拟合？” $\to$ 采用极轻量单步潜空间代理（无多步采样与重训，且临时绕过 `AttentionStore` Hook 防污染），并在评测阶段通过完全异构的 DiffPure / FacePurifier 验证跨架构泛化。 | **Strong** |
| **Sec. 4 Experiments**<br>标准：`2.00 页`<br>*(含表 1、表 2、表 3 + 演化图)* | 在留出黑盒与异构真实扩散净化器上，`SaddleGame-DiffAIM` 显著逆转 DSR 崩塌，最坏列严格击败单信道策略、静态 `/All` 与离线 LP 均衡 $v^*$，且保持视觉高保真与同等推理效率。 | • **表 1**：博弈矩阵与离线 $v^*$ 对比<br>• **表 2**：跨库跨模型主对比 + **单图耗时（s/img）与显存（GB）**<br>• **表 3**：全链条消融（含 `Clean + 大 λ_src`）<br>• $q^{(s)}$ 与熵值跨步演化曲线 | **挑战 1**：“涨点是不是只靠加了 $\lambda_{\text{src}}$？” $\to$ 表 3 第 2 行 `Clean + λ_src=1.5` 直接实证证伪。<br>**挑战 2**：“4 分支 PCGrad 是否严重拖慢速度？” $\to$ 表 2 实测耗时证明预缓存+去 `diversity=5` 后与原版持平。 | **Strong** |
| **Sec. 5 Limitations & Conclusion**<br>标准：`0.50 页`<br>*(紧缩兜底：`0.30 页`，腾出 `0.65 页` 放 22–26 篇精选引用)* | 诚实界定推理期图像级黑盒净化威胁模型边界，总结评测范式（ISR+DSR 双达标）与扩散内生在线博弈方法论贡献。 | • 明确威胁模型覆盖边界与 `img_leaf` 可扩展架构说明 | **挑战**：“面对模型重训蒸馏（FaceLinkGen）或离散码本盲修复（CodeFormer）是否有效？”<br>**防御**：主动在 Limitations 诚实划界——当前轻量单步潜空间与像素代理族聚焦连续流形去噪与几何/压缩信道，重训蒸馏与离散码本重绘属代理族覆盖外边界，留作未来异构代理扩展方向。 | **Strong** |

---

## 七、双死线（12.15 大创 & 12.30 ICME）协同推进时间表

| 阶段与日期窗口 | 核心任务与责任模块 | 强制交付物与门控检查 |
| :--- | :--- | :--- |
| **Stage 1：编码与 30 图止损验证**<br>`11.26 – 12.02`（**硬性止损线**） | 1. 本地零成本切片重算 `DiffAIM_30`（`00000`–`00029`）5 列精确配对基线；<br>2. 实现 `proxy_channels.py`、`saddle_game.py` 与 `main.py` 改造并通过零梯度/值域/符号单元测试；<br>3. 24G GPU 跑完 30 图迷你收益矩阵（原版、4 纯策略、`Static-All`、`Offline-LP v*`、`Ours`）并核验 4 条通关线。 | • 通过 5.2 节全部 4 条通关判据；<br>• 产出 30 图验证日志（含 $q^{(s)}$ 熵轨迹与单图耗时/显存实测）。 |
| **Stage 2：主数据集批量跑数与大创锁数**<br>`12.03 – 12.14`（**保 12.15 大创截稿**） | 1. 过 ARS Stage 2.5 实验完整性门控（严查评测阈值、种子与配对口径一致）；<br>2. 冻结超参跑完 **CelebA-HQ 主集（200～500 张）** 的表 1、表 3 核心消融（含 `Clean + λ_src=1.5`）及主流基线；<br>3. Gemini + ARS 基于已锁定实证与本蓝图完成**中文大创申报书定稿与 `.docx` 导出**（**12 月 15 日提交**）。 | • `research_docs/04_exp_plan_and_results.md`（v1.0，含 CelebA-HQ 真实 CSV 汇总）；<br>• 中文大创申报书终稿（零算力挤占）。 |
| **Stage 3：跨库泛化、异构净化补齐与 6 页成稿**<br>`12.15 – 12.23` | 1. 补齐 **FFHQ 200 张** 跨库泛化与 **DiffPure / 两阶段 FacePurifier** 外部净化评测列；<br>2. 生成图 1、图 2 与 $q^{(s)}$ 演化图，按第 6.1 节版面契约完成 ICME 6 页双栏英文初稿。 | • `04_exp_plan_and_results.md`（v2.0 全量终版）；<br>• ICME 2027 6 页双栏 LaTeX 初稿。 |
| **Stage 4：双库审计、盲审打磨与提前投稿**<br>`12.24 – 12.29`（**保 12.30 截稿**） | 1. ARS 引用忠实度审计（核查全部 22–26 篇文献无虚构、无 L3 歪曲引用）+ 数值一致性核对；<br>2. 双盲匿名检查、页数裁切与模拟盲审微调，**12 月 29 日提前 24 小时完成提交**。 | • 通过双盲与页数合规核验的 ICME 2027 终稿 PDF 及源码归档包。 |
