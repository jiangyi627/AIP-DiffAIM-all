# 方向 A（博弈论极小极大均衡 + 扩散隐私下界）候选方案设计报告

> **定位与依据**：本报告依据 `ccf-humanization`、`ccf-common` 与 `ccf-idea-optimizer` 规范生成，基于 [01_memo_and_novelty.md](file:///d:/idea/research_docs/01_memo_and_novelty.md) 与 [02_diffaim_repro.md](file:///d:/idea/research_docs/02_diffaim_repro.md) 的既有决策和复现基线，并对本地 `DiffAIM` 源码进行了逐行审计。
> **硬性约束对齐**：(1) 全部方案均将用户策略空间 $\Theta^u$ 内生耦合至 `DiffAIM` 扩散采样或内循环梯度引导参数，严禁黑盒离线拼装；(2) 降维吸收方向 B（可微信道/净化免疫与 GAMAN 深越界裕度思想）；(3) 适配 24G 显存与 **2026-12-02** 30 张图迷你收益矩阵止损验证；(4) 契合 ICME 2027（6 页双栏）篇幅体量。
> **事实与假设边界**：第 1 章对代码路径、行号与现有复现数据的陈述均来自直接读取的文件；第 2–4 章提出的动力学、拮抗机理与均衡优势属于待 30 张图迷你矩阵检验的科研假设。

---

## 第 1 章 DiffAIM 源码关键算子定位与可耦合接口审计

### 1.1 四大核心组件精确代码定位

| 核心组件 | 论文记号 | 代码文件与精确位置 | 当前实现行为与默认参数 | 可耦合的策略参数化接口 |
| :--- | :--- | :--- | :--- | :--- |
| **截断步** | $t_s$ | [config.py](file:///d:/idea/DiffAIM/config.py#L13-L24)<br>[inversion_utils.py](file:///d:/idea/DiffAIM/utils/inversion_utils.py#L31-L126) (`sample_xts_from_x0`, `ddpm_inversion`)<br>[main.py](file:///d:/idea/DiffAIM/main.py#L55-L88) (`main`) | `num_diffusion_steps=100`, `skip=60`，故默认 $t_s = T - \text{skip} = 40$（即 $0.4T$，与论文 §4.4 所述 $0.2T\text{--}0.3T$ 略有差异）。`main.py:L58-L65` 从完整轨迹 `xts_all, zs_all` 切片出 `xT, xTs, zs` 与 `timesteps[-zs.shape[0]:]`，再由 `L78-L88` 执行反向去噪外循环。 | 将单点截断推广为**激活时间窗口** $\mathcal{T}_i = [t^{\text{end}}_i, t^{\text{start}}_i]$，在窗口外直通良性步 `xtm1_ori`，窗口内注入引导，实现早/中/晚频谱窗口分化。 |
| **内循环梯度更新** | $G_t$ | [config.py](file:///d:/idea/DiffAIM/config.py#L25-L27)<br>[inversion_utils.py](file:///d:/idea/DiffAIM/utils/inversion_utils.py#L129-L161) (`inversion_reverse_one_step`)<br>[main.py](file:///d:/idea/DiffAIM/main.py#L84-L135) (`main`) | `eps=0.05` ($\kappa$), `steps=10` ($N_a$), `step_size=3` ($\eta$)。外循环每步先算无扰动基准 `xtm1_ori`（`L84-L87`）；内循环 `L89-L132` 将 `[xt_benign, xt_adv]` 拼接（`L94`）单次过 UNet 得 `pred_x0`（`L97`）并经 VAE 解码为 `img`（`L98`），执行梯度上升 `xt_adv = xt_adv + xt_adv.grad * args.step_size`（`L129`）与 $\ell_\infty$ 投影 `clamp(-args.eps, args.eps)`（`L130`）；`L134` 将累计偏移叠加到 `xtm1_ori`。 | (a) 在 `img` 节点插入可微信道池与冲突消解投影；(b) 对 `xt_adv.grad` 与 `noise` 执行潜空间 DWT 分带滤波与分带 $\kappa$-ball 投影；(c) 在内循环中维护动态对手分布 $q_t^{(k)}$。 |
| **损失函数** | $\mathcal{L}_{\text{total}}$ | [config.py](file:///d:/idea/DiffAIM/config.py#L30-L34)<br>[main.py](file:///d:/idea/DiffAIM/main.py#L100-L125)<br>[attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L62-L108) (`compute_weighted_score`)<br>[attentionControl.py](file:///d:/idea/DiffAIM/utils/attentionControl.py#L32-L111) (`register_attention_control`) | `L122-L125` 组装：<br>$\mathcal{L}_{\text{total}} = 10 + \lambda_{\text{id}}\mathcal{L}_{\text{id}} + \lambda_{\text{sem}}\mathcal{L}_{\text{sem}} - \lambda_{\text{str}}\mathcal{L}_{\text{str}} - \lambda_{\text{lpips}}\mathcal{L}_{\text{lpips}}$。<br>其中 `id_loss_weight=1`, `semantic_loss_weight=2`, `structural_loss_weight=0.1`, `lpips_loss_weight=8`, `lpips_eps=0.01`。`semantic_loss` 由 `DownBlock2D` hook 提取 `middle_feature`（`attentionControl.py:L88-L97, L110-L111`）；`structural_loss` 累加分辨率 $\le 32^2$ 自注意力图 MSE（`attentionControl.py:L61-L63`）。 | 替换 `compute_weighted_score` 内原 `target_sim - source_sim + 1` 为 GAMAN 深越界裕度损失；按策略调节 `structural_loss_weight` 或自注意力层深/浅掩码。 |
| **代理集成权重** | $w_i$ | [main.py](file:///d:/idea/DiffAIM/main.py#L68-L69)<br>[attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L103-L108) (`compute_weighted_score`) | `main.py:L68-L69` 均分初始化 `weights = [1/3, 1/3, 1/3]`。每步内循环由 `attack_utils.py:L104-L106` 更新：`new_weights = torch.exp(1 - score_tensor) / torch.sum(torch.exp(1 - score_tensor))`（对应论文 Eq. 10）。 | 推广为 **(FR 代理 $\times$ 反制信道)** 的二维乘性权重矩阵 $W_{k,m}$，或将信道维度正式推导为熵正则对手最优响应 $q_m^{(k)}$。 |

### 1.2 源码级关键审计发现（工程与显存决策依据）

1. **论文公式与开源代码的实现差异**：论文 Eq. 8 声称仅用 UNet 中间层语义散度替换 FR 源特征排斥项，但 [attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L97) 实际仍保留了 `score = target_sim - source_sim + 1`；此外 [main.py](file:///d:/idea/DiffAIM/main.py#L112-L113) 额外加入了论文未着重表述的 Hinge-LPIPS 项（$\max(0, \text{LPIPS} - 0.01)$，权重高达 `8`）。任何新方案的损失尺度都必须与该真实代码基线对齐。
2. **现有增强的局限性**：[attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L6-L59) 中的 `input_noise`（随机高斯噪声）和 `input_diversity`（随机缩放到 0.9 并零填充）仅在 `L81` 以固定概率 `0.5` 调用，既不包含可微 JPEG 量化、高斯模糊或扩散净化模拟，也无法将不同反制对应的策略分化出来。
3. **显存图滞留隐患**：[attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L106) 计算 `new_weights` 时未调用 `.detach()`。在 `main.py:L101` 将 `weights` 跨迭代回传并参与后续 `weighted_score` 求导时，若内循环增加复杂算子而不做 `.detach()`，会触发跨迭代计算图残留或报错。改造时必须显式 `.detach()` 权重变量。
4. **24G 显存与 12 月 2 日加速关键路径**：
   - **反演共享缓存**：[ddpm_inversion](file:///d:/idea/DiffAIM/utils/inversion_utils.py#L91-L126) 生成的 `xts_all, zs_all` 仅依赖原图 $I_{\text{src}}$，与用户策略 $\theta^u_i$ 无关。对 30 张图 $\times$ 5 种纯策略，只需执行 **30 次**反演并缓存至磁盘/内存即可供所有策略复用，直接节省约 35%–40% 的总运行时间。
   - **单次 UNet+VAE 反传原则**：所有图像域可微信道算子 $\{n_m\}$ 均作用在同一个 `img = ldm.vae.decode(...)` 输出张量上。即使引入多信道梯度冲突投影，也只需在 `img` 节点切断后分别对轻量的 FR 模型求 $\nabla_{\text{img}} \mathcal{L}_m$，合成单一图像梯度后对 `UNet + VAE` 执行 **1 次**反向传播，可将 512×512 单步峰值显存锁定在 24G 安全线内。

---

## 第 2 章 候选方案一：TrajGame-DiffAIM（时间步窗口 × 信道免疫权重的轨迹级内生博弈）

### 2.1 核心洞察与拮抗机理

在有限感知预算（`eps=0.05`、Hinge-LPIPS $\le 0.01$）与有限步数（$N_a=10$）约束下，不存在能同时在所有反制手段下达到绝对最优的单一扩散保护轨迹。其物理根源在于**扩散去噪的时间步频谱特性与反制破坏机制之间存在结构性拮抗**：

1. **高频变换反制（JPEG 压缩、高斯模糊/下采样）**：主要抹除像素域中高频纹理，但保留图像全局低/中频轮廓。对抗这类反制需要更早切入去噪窗口（例如 $0.45T \to 0.15T$）以利用中低频结构建立抗压扰动，同时把内循环梯度权重倾斜至可微 JPEG 与模糊算子；但过早干预会推高 LPIPS/结构偏差并压低 Clean/轻变换下的隐蔽性。
2. **扩散净化与两阶段重建反制（DiffPure、FacePurifier）**：通过前向加噪重采样将样本拉回自然人脸流形，并依次执行分辨率与色彩重建，导致浅层边界扰动被彻底洗白。对抗这类反制需要后期深推扰动（如 $0.35T \to 0.05T$）结合 **GAMAN 深越界裕度**，以及潜空间单步去噪免疫代理 $n_{\text{pur}}$；但过度深推在无净化（Clean）场景下不仅浪费预算，还会引发画质伪影风险。
3. **朴素平均融合 `/All` 为何在有限步数下失效**：若将所有时间步全部打开且对所有信道等权求和，一方面早期步破坏视觉自然度触发强 `lpips_loss`/`structural_loss` 惩罚，另一方面不同信道的梯度方向在内循环彼此抵消，导致各单一信道均无法取得足够深的决策边界裕度。

因此，**TrajGame-DiffAIM** 将用户的策略空间 $\Theta^u$ 直接定义为**扩散采样轨迹控制元组**（时间步激活窗口 $\mathcal{T}_i$、信道免疫权重分布 $\boldsymbol{\alpha}_i$、GAMAN 裕度参数 $\gamma_i$）。每张输入人脸按极小极大纳什均衡分布 $p^*$ 随机采样一套耦合轨迹参数执行生成，使得任何单一看破特定窗口或特定信道的未知反制策略都无法稳定击穿系统。

### 2.2 数学形式化定义

#### (1) 内生耦合策略空间与反制空间
* **用户策略空间 $\Theta^u = \{\theta^u_1, \dots, \theta^u_K\}$**：每个纯策略是一个四元组：
  $$\theta^u_i = \big(\mathcal{T}_i = [t^{\text{end}}_i, t^{\text{start}}_i],\ \boldsymbol{\alpha}_i \in \Delta^M,\ \gamma_i \ge 0,\ \delta_i > 0\big)$$
  其中 $\mathcal{T}_i$ 指定启用内循环对抗引导的时间步区间；$\boldsymbol{\alpha}_i = (\alpha_{i,1}, \dots, \alpha_{i,M})$ 为免疫算子池 $\{n_m\}_{m=1}^M$（$M=4$：恒等信道 $n_{\text{id}}$、可微 JPEG $n_{\text{jpeg}}$、可微高斯模糊/缩放 $n_{\text{blur}}$、基于 LDM 自身 UNet 单步前向加噪-去噪的潜空间净化免疫代理 $n_{\text{pur}}$）上的混合权重；$\gamma_i$ 与 $\delta_i$ 控制 GAMAN 深越界推力。
  * **典型特化策略池（$K=5$，适配 12 月 2 日验证）**：
    1. $\theta^u_{\text{std}}$（保真锚点）：晚窗口 $[1, 30]$，偏重 $n_{\text{id}}$（$\boldsymbol{\alpha}=[0.7, 0.1, 0.1, 0.1]$），中等裕度；
    2. $\theta^u_{\text{comp}}$（抗有损压缩）：中-晚窗口 $[5, 45]$，偏重 $n_{\text{jpeg}}$（$\boldsymbol{\alpha}=[0.1, 0.7, 0.1, 0.1]$）；
    3. $\theta^u_{\text{geom}}$（抗滤波与缩放）：中-晚窗口 $[5, 45]$，偏重 $n_{\text{blur}}$（$\boldsymbol{\alpha}=[0.1, 0.1, 0.7, 0.1]$）；
    4. $\theta^u_{\text{pur}}$（抗扩散净化）：深推晚窗口 $[1, 35]$，偏重 $n_{\text{pur}}$（$\boldsymbol{\alpha}=[0.1, 0.1, 0.1, 0.7]$）+ 高 $\gamma_i, \delta_i$；
    5. $\theta^u_{\text{all}}$（均衡对照策略）：全窗口 $[1, 40]$，均权 $\boldsymbol{\alpha}=[0.25, 0.25, 0.25, 0.25]$（用于验证混合策略是否严格优于静态全开 `/All`）。
* **识别器反制空间 $\Theta^r = \{r_1, \dots, r_L\}$**：包含 Clean（无处理）、JPEG（$Q=50/75$）、Gaussian Blur + Resize、DiffPure（扩散单/多步净化）或两阶段净化代理，以及真实串行组合变换（如 JPEG $\circ$ Resize 或 Blur $\circ$ DiffPure）。

#### (2) 窗口门控引导与 GAMAN 深越界免疫损失
外循环在时间步 $t$ 的状态转移方程改写为时间步条件门控形式：
$$\hat{x}_{t-1} = \begin{cases} \hat{\mu}_t(\hat{x}_t) + \sigma_t z_t + G_t(\theta^u_i), & t \in \mathcal{T}_i, \\ \hat{\mu}_t(\hat{x}_t) + \sigma_t z_t, & t \notin \mathcal{T}_i \text{（与良性分支对齐直通）} \end{cases}$$

当 $t \in \mathcal{T}_i$ 时，吸收 2017 AIP 中的 GAMAN“跨越决策边界后继续固定步深推以远离脆弱边界”思想，针对白盒代理 FR 模型 $\mathcal{M}_k$ 与信道 $n_m$，以工作点阈值 $\tau_k$（如 $\text{FAR}=0.01$ 对应余弦阈值）为锚点定义**相对阈值深越界裕度**：
$$m_{k,m}(I_t) = \big(\cos(\mathcal{M}_k(n_m(I_t)), \mathcal{M}_k(I_{\text{tgt}})) - \tau_k\big) + \gamma_i \big(\cos(\mathcal{M}_k(n_m(I_t)), \mathcal{M}_k(I_{\text{tgt}})) - \cos(\mathcal{M}_k(n_m(I_t)), \mathcal{M}_k(I_{\text{src}}))\big)$$
其中 $I_t = \mathcal{D}(\hat{x}_0^t)$。为防止样本已充分越界后仍继续盲目推高导致视觉崩坏，采用平滑饱和裕度损失（Softplus Margin）：
$$\psi_{\delta_i}(m) = -\frac{1}{\kappa_m} \log\!\big(1 + \exp(\kappa_m(\delta_i - m))\big)$$
（当 $m < \delta_i$ 时梯度近似线性驱动继续深越界，当 $m \gg \delta_i$ 时梯度指数衰减自动让位于感知保真项）。最终信道免疫聚合得分定义为：
$$\mathcal{L}_{\text{id}}^{\text{traj}}(\hat{x}_t; \theta^u_i) = \sum_{k=1}^{N_m} w_k \sum_{m=1}^{M} \alpha_{i,m}\, \psi_{\delta_i}\!\big(m_{k,m}(\mathcal{D}(\hat{x}_0^t))\big)$$
对于 $m = \text{pur}$ 的潜空间净化免疫代理 $n_{\text{pur}}$，可直接利用已加载的 LDM UNet（`torch.no_grad()` 或直通估计 STE）对 $\hat{x}_0^t$ 施加固定小步前向加噪 $\tilde{x}_{t_p} = \sqrt{\bar{\alpha}_{t_p}}\hat{x}_0^t + \sqrt{1-\bar{\alpha}_{t_p}}\epsilon$ 并单步去噪预测 $\tilde{x}_0^{\text{pur}}$ 后再经 $\mathcal{D}$ 解码，无需引入额外扩散模型显存。

#### (3) 极小极大均衡与统计置信隐私下界
对验证/测试集构建黑盒识别率收益矩阵 $P \in [0, 1]^{K \times L}$，其中 $P_{ij} = \text{RR}(\theta^u_i, r_j) = 1 - \text{ASR}(\theta^u_i, r_j)$（识别器收益为匹配成功率，用户收益为隐私保护率 $1 - P_{ij}$）。由 von Neumann 极小极大定理，用户最优混合策略 $p^* \in \Delta^K$ 及其博弈值 $v^*$ 通过线性规划求解：
$$\min_{p \in \Delta^K,\, v \in [0,1]} v \quad \text{s.t.}\quad \sum_{i=1}^K p_i P_{ij} \le v,\ \forall j \in \{1,\dots,L\}$$
**隐私保护下界定理（有限样本推广）**：若从 $N$ 个独立人脸样本估计出经验矩阵 $\hat{P}$，则对识别器的**任意未知纯策略或混合策略** $q \in \Delta^L$，采用 $p^*$ 的期望隐私保护率满足理论下界：
$$\mathbb{E}_{i \sim p^*,\, j \sim q}\big[1 - P_{ij}\big] \ge 1 - \hat{v}^* - \sqrt{\frac{\ln(2KL / \delta_{\text{conf}})}{2N}}$$
该式以至少 $1 - \delta_{\text{conf}}$ 的置信度给出不依赖识别器反制知识的最坏情况隐私保证。

### 2.3 与 2017 AIP 及近期工作的本质差异

| 对比维度 | AIP (ICCV 2017) | DiffAIM (ACM MM 2025) / WDP (CVPR 2025) | TrajGame-DiffAIM（本方案） |
| :--- | :--- | :--- | :--- |
| **策略载体** | 像素级加性 $\ell_2$ 噪声，无扩散潜空间 | 单一静态截断步/单一静态去噪轨迹 | **扩散时间步窗口 $\mathcal{T}_i$ + 内循环信道权重 $\boldsymbol{\alpha}_i$ + GAMAN 裕度 $(\gamma_i, \delta_i)$** |
| **信道与净化免疫** | 仅像素平移/噪声/模糊；无扩散净化 | DiffAIM 仅随机缩放/噪声；WDP 仅削弱内部净化 | 将可微 JPEG/模糊与基于 LDM 的单步净化代理嵌入内循环，显式建模对抗代价拮抗 |
| **理论保证** | 经验矩阵 Minimax 下界（无有限样本界） | 无博弈均衡与最坏情况数学下界 | 轨迹级极小极大值 $1 - v^*$ + 有限样本 Hoeffding 置信隐私下界 |

### 2.4 需要修改的 DiffAIM 具体文件与函数位置

1. **`DiffAIM/config.py`** (`get_args`, `L4-L39`)：新增 `--t_start` (int, 默认 40)、`--t_end` (int, 默认 1)、`--channel_weights` (float nargs=4)、`--gamma_gaman` (float, 默认 0.5)、`--margin_delta` (float, 默认 0.15)、`--cache_inversion` (store_true)。
2. **`DiffAIM/utils/channels.py`**（新增模块）：实现全可微图像域算子 `diff_jpeg(img, quality)`（基于 DCT 软量化/STE）、`diff_blur_resize(img, sigma, scale)` 与 `latent_purify_proxy(ldm, pred_x0, t_pur, z_pur)`（复用已驻留显存的 `ldm.unet` 单步去噪，不加载第二个大模型）。
3. **`DiffAIM/utils/attack_utils.py`** (`compute_weighted_score`, `L62-L108`)：
   - 将 `L81` 固定调用 `input_diversity(input_noise(img))` 替换为可微信道算子池 `{n_m}`；
   - 将 `L97` 替换平滑饱和 GAMAN 裕度函数 $\psi_{\delta_i}(m_{k,m})$ 并按 `channel_weights` 聚合；
   - 在 `L106` 更新 `new_weights` 后添加 `.detach()`，切断跨迭代显存残留。
4. **`DiffAIM/main.py`** (`main`, `L17-L142`)：
   - `L55-L60`：增加按图像名缓存/读取 `xts_all, zs_all` 的逻辑，使同图多种纯策略共享 1 次 `ddpm_inversion`；
   - `L78-L134`：在外循环增加时间步窗口判断 `if args.t_end <= int(t_idx) <= args.t_start:`，窗口外直接令 `xt = xtm1_ori` 跳过内循环梯度计算，既实现窗口分化又大幅减少非激活步的显存与耗时。
5. **`DiffAIM/game_solver.py`**（新增独立求解脚本）：读入各纯策略在反制集上的 black-box ASR CSV，调用 `scipy.optimize.linprog` 求解 $(p^*, q^*, v^*)$ 与 Hoeffding 置信下界。

### 2.5 24G 显存、12 月 2 日可行性与证伪判据
* **显存与算力估算**：非激活时间步跳过内循环；激活步仍仅需 1 次 `UNet` + `VAE.decode` 反向传播（唯一额外开销为 `n_pur` 的 1 次无梯度或 STE UNet 前向，约 +1.5G 显存）。在 24G GPU 上 512×512 显存预计约 15–18G；30 张图共享反演后运行 5 个策略预计 3–5 小时可出完整 5×5 迷你矩阵，稳妥赶在 12 月 2 日前完成。
* **核心证伪判据（30 张图死线）**：如果在 30 张图迷你矩阵中，四个特化策略在各自对应反制下未出现交叉占优（例如某个单一纯策略或 `/All` 在所有反制行上同时绝对压倒其他策略，导致 LP 退化为单点纯策略 $p^*_k = 1.0$），则说明时间窗口与信道权重之间缺乏真实博弈拮抗，需淘汰该方案或切换至结构性更强的耦合维度。

---

## 第 3 章 候选方案二：SpecGame-DiffAIM（潜空间频谱子带正交分配 × 双层博弈）

### 3.1 核心洞察与拮抗机理

在标准 `DiffAIM`（[main.py](file:///d:/idea/DiffAIM/main.py#L129-L132)）中，内循环梯度的累加与 $\ell_\infty$ 裁剪 `clamp(-eps, eps)` 是在**潜空间全频带像素级均匀执行**的。这导致一个隐蔽的频谱失配矛盾：

1. **高频扰动易被压缩与净化清洗**：潜变量 $64 \times 64$ 空间中的高频分量（LH/HL/HH 子带）虽然视觉感知最隐蔽，梯度也最容易向这些高频分量集中以躲避 `lpips_loss` 和 `structural_loss`（`AttentionStore` 自注意力结构约束）；但高频能量在经过 JPEG 量化、高斯滤波或 DiffPure 前向加噪时首当其冲被滤除。
2. **低频扰动抗造但触发视觉与结构失真**：潜变量 LL 低频子带编码面部几何轮廓、肤色与整体布局，在此注入强扰动具有极强抗 JPEG/抗滤波能力，但受到 `DiffAIM` 现行无差别的 `structural_loss` 强抑制，且能量集中于低频极易在强攻击下产生面部色斑/变形，或被面向结构重建的两阶段净化器捕捉。
3. **与 MIRAGE（ECCV 2026）的根本区别**：MIRAGE 在**像素域**采用固定前馈网络仅对 LL 低频子带加随机身份扰动，缺乏对扩散净化器的对抗能力，也无博弈分配机制；而 **SpecGame-DiffAIM** 将用户策略 $\Theta^u$ 直接内生定义为**扩散潜空间梯度 $G_t$ 的正交 2D Haar-DWT 频谱子带分配与分带 $\kappa$-ball 投影策略**，配合内循环 **FR 代理 $\times$ 信道二维乘性权重更新（Micro-Game）** 与外层 **频谱子带极小极大均衡（Macro-Game）**。不同纯策略在潜空间频域占据互不重叠的“生态位”，从频谱几何上迫使策略间产生真实的抗压-保真权衡与交叉优势。

### 3.2 数学形式化定义

#### (1) 潜空间正交 DWT 分带投影策略
记单层正交 2D Haar 小波变换为 $\mathcal{W}: \mathbb{R}^{4 \times h \times w} \to \{\text{LL}, \text{LH}, \text{HL}, \text{HH}\} \in (\mathbb{R}^{4 \times \frac{h}{2} \times \frac{w}{2}})^4$（对 512×512 图像，$h=w=64$，每个子带为 $4 \times 32 \times 32$）。定义用户纯策略 $\theta^u_i$ 为潜空间频带控制参数：
$$\theta^u_i = \big(\mathbf{m}_i = (m^{\text{LL}}_i, m^{\text{LH}}_i, m^{\text{HL}}_i, m^{\text{HH}}_i),\ \boldsymbol{\kappa}_i = (\kappa^{\text{LL}}_i, \kappa^{\text{LH}}_i, \kappa^{\text{HL}}_i, \kappa^{\text{HH}}_i),\ \lambda_{\text{str},i}\big)$$
其中 $\mathbf{m}_i$ 为各小波子带的梯度增益系数，$\boldsymbol{\kappa}_i$ 为各子带独立 $\ell_\infty$ 预算上限（总能量受等价感知预算约束），$\lambda_{\text{str},i}$ 调节 `AttentionStore` 自注意力结构损失强度（释放或收紧低频结构移动空间）。内循环第 $k$ 步的潜空间频谱投影梯度更新取代原 `main.py:L129-L131`：
$$G_t^k(\theta^u_i) = \mathcal{W}^{-1}\!\left( \bigoplus_{b \in \{\text{LL},\text{LH},\text{HL},\text{HH}\}} \operatorname{Clip}_{[-\kappa^b_i,\, \kappa^b_i]}\!\Big(\big[\mathcal{W}(G_t^{k-1})\big]_b + \eta \cdot m^b_i \cdot \big[\mathcal{W}(\nabla_{\hat{x}_t}\mathcal{L}_{\text{total}})\big]_b\Big) \right)$$
* **策略生态位构建（$K=5$）**：
  - $\theta^u_{\text{low}}$（低频抗压缩型）：强 $m^{\text{LL}}, \kappa^{\text{LL}}$，适度放宽 $\lambda_{\text{str}}$，弱高频；
  - $\theta^u_{\text{mid}}$（定向边缘中频型）：能量集中于 $\text{LH}+\text{HL}$ 水平/垂直边缘带，平衡抗缩放与高 SSIM；
  - $\theta^u_{\text{high}}$（隐蔽高频保真型）：能量集中于 $\text{HH}$ 与部分中频，低 $\text{LL}$ 预算，主攻 Clean 与轻量反制下极高 PSNR/SSIM；
  - $\theta^u_{\text{multi}}$（跨频谱抗净化型）：宽带均匀分配 + 强 GAMAN 深推，对抗扩散净化器的多尺度重采样；
  - $\theta^u_{\text{base}}$（原版平权基线对照）：等价无频谱偏置。

#### (2) 内循环二维（FR 代理 $\times$ 信道）乘性权重微观博弈（Micro-Game）
原版 `DiffAIM` 在 [attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L106) 仅维护一维 FR 代理权重 $w_k$。本方案将其严谨推广为二维联合权重矩阵 $W \in \Delta^{N_m \times M}$（$N_m$ 个白盒 FR 代理 $\times$ $M$ 个可微信道）：
$$S_{k,m}(\hat{x}_0^t) = \big(\cos(\mathcal{M}_k(n_m(I_t)), \mathcal{M}_k(I_{\text{tgt}})) - \tau_k\big) - \gamma_{\text{src}} \cos(\mathcal{M}_k(n_m(I_t)), \mathcal{M}_k(I_{\text{src}}))$$
$$\mathcal{L}_{\text{id}}^{\text{2D}} = \sum_{k=1}^{N_m} \sum_{m=1}^{M} W_{k,m}\, \psi_\delta(S_{k,m}), \qquad W_{k,m}^{(t+1)} = \frac{\exp\!\big(\eta_w (\delta - S_{k,m})\big)}{\sum_{k',m'} \exp\!\big(\eta_w (\delta - S_{k',m'})\big)}$$
二维权重矩阵让内循环梯度自动聚焦当前频谱策略下**最薄弱的“(代理模型, 信道)”短板**，同时通过外层的频谱子带混合策略博弈（Macro-Game）对不同频谱生态位求极小极大均衡 $p^* = \arg\min_{p \in \Delta^K} \max_{q \in \Delta^L} p^\top P q$，给出最坏情况保护下界 $1 - v^*$。

### 3.3 与 2017 AIP 及近期工作的本质差异

| 对比维度 | MIRAGE (ECCV 2026) | DiffAIM (ACM MM 2025) | SpecGame-DiffAIM（本方案） |
| :--- | :--- | :--- | :--- |
| **频域作用空间** | 像素域前馈网络 2D-DWT，仅改 LL 子带 | 无频域分解，全频带统一 $\ell_\infty$ 裁剪 | **LDM 潜空间梯度 2D-DWT 正交分带滤波与分带 $\kappa$-ball 投影** |
| **反制应对范式** | 静态固定扰动，未建模扩散净化器与博弈 | 固定随机噪声与缩放 | **微观 2D-MWU（代理×信道）+ 宏观频谱生态位 Minimax 均衡** |
| **与 2017 AIP 差异** | 非博弈方法 | 非博弈方法 | 以潜空间小波子带流形分配替换像素级黑盒纯策略 |

### 3.4 需要修改的 DiffAIM 具体文件与函数位置

1. **`DiffAIM/utils/spectral_ops.py`**（新增模块）：纯 PyTorch 卷积实现的零额外依赖可微正交 `haar_dwt2d(x)` 与 `haar_idwt2d(ll, lh, hl, hh)`，以及分带预算裁剪函数 `spectral_band_project(g_prev, grad, mask_m, kappa_bands, step_size)`。
2. **`DiffAIM/utils/channels.py`**（新增模块）：同方案一，提供可微 JPEG、Blur/Resize 与单步潜空间去噪免疫代理。
3. **`DiffAIM/utils/attack_utils.py`** (`compute_weighted_score`, `L62-L108`)：将一维 `weights`（长度 $N_m$）升级为二维矩阵 `weights_2d`（形状 $N_m \times M$），在 `L104-L107` 执行二维指数权重更新并 `.detach()`。
4. **`DiffAIM/main.py`** (`main`, `L68-L132`)：
   - `L68-L69`：初始化均匀二维权重 `weights_2d = torch.full((len(surrogate_models), num_channels), ...)`；
   - `L124`：使用策略相关的 `--structural_loss_weight`；
   - `L127-L132`：替换原 `xt_adv = xt_adv + xt_adv.grad * args.step_size` 与 `clamp(-args.eps, args.eps)` 为 `spectral_band_project(...)`，并确保反演轨迹缓存复用。
5. **`DiffAIM/utils/attentionControl.py`** (`_accumulate_attention_loss`, `L61-L63`)：可选扩展按层位置（`down`/`mid`/`up`）调节自注意力结构权重，避免强锁低频结构与 `LL` 频谱策略冲突。
6. **`DiffAIM/config.py`** & **`DiffAIM/game_solver.py`**：新增 `--band_gains` (4 floats)、`--band_eps` (4 floats)、`--mwu_eta` (float) 与均衡求解器。

### 3.5 24G 显存、12 月 2 日可行性与证伪判据
* **显存与算力估算**：2D Haar-DWT 对 $4 \times 64 \times 64$ 张量的计算开销不足 0.1 ms 且几乎不占显存；若每个策略激活相同的 40 个截断步，30 张图 $\times$ 5 策略在共享 `ddpm_inversion` 缓存后可在 24G GPU 上约 4–6 小时跑完，满足 12 月 2 日节点。
* **核心证伪判据与审稿风险警示**：
  1. **证伪判据**：若在 30 张图测试中，`LL` 低频主导策略因与 `AttentionStore` 结构损失或 `LPIPS` 约束耦合过紧而无法跨过黑盒 FR 阈值（或一旦提高 $\kappa^{\text{LL}}$ 就立刻出现不可接受的人脸纹理伪影），导致“低频抗压策略”在矩阵中全面劣于全频带策略，则频谱生态位分化假设不成立。
  2. **查新防撞车风险**：ECCV 2026 的 **MIRAGE** 已占坑“DWT 低高频解耦 + 抗 JPEG”。尽管本方案作用于 LDM 潜空间梯度投影与博弈均衡，投稿时仍须在 Related Work 和 Method 中显式、精准地切割两者的数学空间（潜空间扩散梯度投影 vs. 像素域前馈网络）与任务目标（未知反制最坏下界 vs. 单一固定增强）。

---

## 第 4 章 候选方案三：SaddleGame-DiffAIM（内循环熵正则在线鞍点动力学与冲突消解引导）

### 4.1 核心洞察与拮抗机理

前两套方案将博弈主要构建在“不同轨迹参数策略”的宏观离散选择上，虽然形式严谨，但在实际单张人脸部署时存在两个深层痛点：

1. **样本异质性与单图抽签方差**：不同源人脸–目标人脸对的几何与肤色特征差异极大，在某张脸上表现稳健的策略在另一张脸上可能恰好命中弱点；而且离散混合策略在单张图像上执行随机抽签时，虽然期望收益最优，但单次抽样依然存在抽到非最优纯策略的方差。
2. **DiffAIM 原有 `exp(1 - score)` 公式缺乏博弈动力学解释且多信道直接相加会相互抵消**：审计 [attack_utils.py](file:///d:/idea/DiffAIM/utils/attack_utils.py#L106) 发现，DiffAIM 原版用启发式公式 $w_k \propto \exp(1 - S_k)$ 更新代理权重，但没有利用其背后的**熵正则极小极大镜像下降（Entropy-Regularized Minimax / Mirror Descent）**结构；同时，若直接在内循环对多个可微信道损失简单求和（`/All`），来自 JPEG、模糊、净化代理在像素空间的梯度 $\nabla_{\text{img}} \mathcal{L}_m$ 往往存在负余弦夹角（梯度方向互相打架），导致有效更新幅度衰减。

**SaddleGame-DiffAIM** 给出了一种更本质的内生耦合方式：**把识别器的混和反制分布 $q_t^{(k)} \in \Delta^M$ 直接作为内生对手变量嵌入 `DiffAIM` 每一个去噪时间步的内循环中**，将去噪引导步重铸为约束**在线熵正则双人零和鞍点博弈（Online Saddle-Point Guidance）**。同时在 `img = ldm.vae.decode(...)` 节点拆分链式法则，对冲突信道梯度执行投影消解（PCGrad），再用单一聚合图像梯度一次反传回潜变量。外层再以不同的对手响应温度 $\beta$（探索–集中权衡）与先验偏置构造轨迹级策略池 $\Theta^u$，同时实现**单图轨迹级自适应修补短板**与**全局极小极大最坏情况保护下界**。

### 4.2 数学形式化定义

#### (1) 内循环约束在线熵正则鞍点目标
在去噪步 $t \in [1, t_s]$ 的第 $k$ 次内循环迭代中，将用户潜变量引导方向 $G_t$（最大化最坏信道越界裕度）与识别器在线混合反制分布 $q \in \Delta^M$（最小化用户得分、即寻找当前图像最脆弱的反制组合）建模为如下鞍点问题：
$$\max_{\|G_t\|_\infty \le \kappa}\ \min_{q \in \Delta^M}\ \mathcal{J}(G_t, q; \hat{x}_t) := \sum_{m=1}^{M} q_m \sum_{k'=1}^{N_m} w_{k'}\, \psi_\delta\!\big(m_{k',m}(\mathcal{D}(\hat{x}_0^t))\big) - \mathcal{R}_{\text{vis}}(\hat{x}_t, x_t) + \beta_t H(q)$$
其中 $\mathcal{R}_{\text{vis}}$ 整合语义散度增益反向惩罚、结构自注意力 MSE 与 Hinge-LPIPS，$H(q) = -\sum_{m=1}^M q_m \log q_m$ 为香农熵正则项，$\beta_t > 0$ 为时间步温度超参。

#### (2) 对手闭式 Gibbs 最优响应与图像域 PCGrad 单次反传
内循环每次迭代包含严格的两步交替动力学：
1. **识别器对手精确闭式最优响应（Inner Min）**：固定当前潜变量 $\hat{x}_t^{(k)}$，对上式关于 $q \in \Delta^M$ 求 KKT 极小值，可得唯一全局闭式解（Gibbs 分布）：
   $$q_m^{(k)} = \frac{\exp\!\left(-\frac{1}{\beta_t}\sum_{k'=1}^{N_m} w_{k'}\, \psi_\delta\!\big(m_{k',m}(I_t)\big)\right)}{\sum_{l=1}^{M} \exp\!\left(-\frac{1}{\beta_t}\sum_{k'=1}^{N_m} w_{k'}\, \psi_\delta\!\big(m_{k',l}(I_t)\big)\right)}$$
   注：当 FR 代理权重 $w_{k'}$ 同理按熵正则对偶更新时，DiffAIM 原有的启发式 `exp(1 - Score)` 公式在数学上被严格统一为**双重熵正则在线极大极小镜像下降特例**。
2. **图像域梯度冲突消解（PCGrad）与单次 UNet+VAE 反传（Outer Max）**：
   先分别计算各信道关于中间图像 $I_t = \mathcal{D}(\hat{x}_0^t)$ 的梯度 $g_m = \nabla_{I_t} \sum_{k'} w_{k'} \psi_\delta(m_{k',m}(I_t))$。当信道 $m$ 与任意其他激活信道 $l$ 存在梯度冲突（$\langle g_m, g_l \rangle < 0$）时，在图像域投影剔除冲突分量：
   $$\tilde{g}_m \leftarrow \tilde{g}_m - \frac{\langle \tilde{g}_m, g_l \rangle}{\|g_l\|_2^2 + \varepsilon} g_l$$
   随后按对手实时分布 $q^{(k)}$ 加权合成单一有效图像梯度 $g^*_{\text{img}} = \sum_{m=1}^M q_m^{(k)} \tilde{g}_m$，利用链式法则 `torch.autograd.grad(I_t, xt_adv, grad_outputs=g*_img)` 与结构/语义/LPIPS 梯度合并，对庞大的 UNet 和 VAE 解码器**仅执行 1 次反向传播**更新 $G_t^k$。

#### (3) 双层保证：单图在线遗憾界 + 宏观极小极大混合策略均衡
尽管在线鞍点引导在单图层面具备自适应填补短板的能力，不同图像与不同退火温度 $\beta_t$（例如：低温 $\beta$ 极度盯死单图最弱信道、高温 $\beta$ 均匀兼顾防过拟合）以及时间窗口截断仍存在对未知极端反制（如强 FacePurifier 或组合变换）的残余权衡。因此将**温度调度策略与特化截断窗口策略**共同组成用户外层策略集 $\Theta^u = \{\theta^u_{\text{saddle}(\beta_{\text{low}})}, \theta^u_{\text{saddle}(\beta_{\text{anneal}})}, \theta^u_{\text{comp}}, \theta^u_{\text{pur}}, \theta^u_{\text{std}}\}$，求解全局极小极大纳什均衡 $p^*$。这使得系统既通过内循环鞍点抬高单条纯策略自身的最坏情况 ASR（压缩反制掉点幅度），又通过外层混合均衡给出理论可证隐私下界。

### 4.3 与 2017 AIP 及近期工作的本质差异

| 对比维度 | AIP (ICCV 2017) | ARFP (arXiv 2026) | SaddleGame-DiffAIM（本方案） |
| :--- | :--- | :--- | :--- |
| **博弈发生阶段** | 纯离线离散矩阵求解（生成阶段无博弈） | 训练期对抗重建循环（非扩散免训练） | **在线去噪内循环连续熵正则鞍点博弈 + 外层离散极小极大均衡** |
| **多反制梯度冲突处理** | 简单损失求和（EOT 风格），未处理梯度冲突 | 串行联合训练，未解耦冲突梯度 | **在 VAE 解码 `img` 节点拆分链式法则并执行 PCGrad 冲突投影** |
| **理论解释力** | 仅给出静态常和博弈最优值 | 无博弈均衡与最坏下界 | **同时统一了 DiffAIM 原版 `exp(1-score)` 权重与 Gibbs 最优响应动力学** |

### 4.4 需要修改的 DiffAIM 具体文件与函数位置

1. **`DiffAIM/utils/channels.py`**（新增模块）：提供可微 JPEG、Blur/Resize 与 LDM 单步潜空间净化免疫代理。
2. **`DiffAIM/utils/attack_utils.py`** (`compute_weighted_score`, `L62-L108`)：重构为 `compute_saddle_minimax_grad(surrogate_models, img, x_src, x_target, weights_fr, q_ch, beta_temp, margin_delta, use_pcgrad)`：
   - 对每个信道 $m$ 构造计算图分支计算裕度损失 $\mathcal{L}_{\text{margin}, m}$ 并用 `torch.autograd.grad(loss_m, img_detached)`（设 `img_leaf = img.detach().requires_grad_(True)`）独立求取 $g_m \in \mathbb{R}^{B \times 3 \times H \times W}$；
   - 基于各信道当前损失更新对手 Gibbs 分布 `q_ch`（`.detach()`）；
   - 执行图像域 PCGrad 投影并按 `q_ch` 加权返回合成图像梯度 `g_img_star` 及更新后的 `(weights_fr, q_ch)`。
3. **`DiffAIM/main.py`** (`main`, `L68-L132`)：
   - `L68-L69`：同步初始化 `weights_fr` 与 `q_ch`；
   - `L98-L128`：获得 `img = ldm.vae.decode(...)` 后调用 `compute_saddle_minimax_grad` 得到 `g_img_star`（不直接把 `id_loss` 标量加进 `loss`），再构建纯视觉保留标量损失 `loss_vis = 10 + sem * w_sem - str * w_str - lpips * w_lpips`；
   - 通过组合反传 `torch.autograd.grad(outputs=[img, loss_vis], inputs=xt_adv, grad_outputs=[g_img_star * args.id_loss_weight, torch.ones_like(loss_vis)])`（保留符号对齐梯度上升方向），实现 **UNet + VAE 仅 1 次反传**。
4. **`DiffAIM/config.py`** (`L4-L39`) & **`DiffAIM/game_solver.py`**：新增 `--beta_temp` (float)、`--beta_anneal` (bool)、`--use_pcgrad` (store_true)、`--margin_delta` (float) 与宏观均衡求解。

### 4.5 24G 显存、12 月 2 日可行性与证伪判据
* **显存与算力估算**：虽然每个内循环迭代需对轻量级 FR 代理（IRSE50/FaceNet/MobileFace 共计不到 150M 参数）进行 $M=4$ 次局部图像域求导，但 **SD v1.5 UNet (~860M) 与 VAE Decoder 仍严格只反传 1 次**。24G 显存下运行 512×512 峰值显存预计控制在 17–20G；共享反演缓存下 30 张图 $\times$ 5 策略约 5–7 小时完成，满足 12 月 2 日前交付。
* **核心证伪判据（30 张图死线）**：
  1. 若开启动态鞍点分布 $q_t^{(k)}$ + PCGrad 后，单个连续策略自身的**跨反制最坏 ASR**并未明显超越静态均权 `/All` 或无 PCGrad 对照组（说明梯度在图像域并无显著方向冲突，或 10 步内循环来不及完成镜像下降收敛）；
  2. 若所有在线鞍点策略几乎在所有反制列上严格支配其他纯策略或与某单一反制完全同构，可能导致外层离散均衡丧失多样性意义（此时需将贡献叙事收束为“内循环连续在线极小极大鞍点博弈”，或缩减纯离散混合策略比例）。

---

## 第 5 章 三套候选方案横向对比与 12 月 2 日验证衔接

### 5.1 横向对比矩阵

| 评估维度 | 方案一：TrajGame-DiffAIM | 方案二：SpecGame-DiffAIM | 方案三：SaddleGame-DiffAIM |
| :--- | :--- | :--- | :--- |
| **内生耦合锚点** | 扩散截断时间窗口 $\mathcal{T}_i$ + 内循环信道免疫权重 $\boldsymbol{\alpha}_i$ + GAMAN 裕度 | 潜空间 2D Haar-DWT 子带掩码 $\mathbf{m}_i$ + 分带 $\kappa_i$ + 二维 MWU | 内循环对手 Gibbs 最优响应 $q_t^{(k)}$ + 图像域 PCGrad 投影 + 温度策略池 |
| **解决拮抗的物理机理** | 利用扩散去噪从低频到高频的时间演化规律，按反制穿透深度分配干预窗口 | 利用正交小波子带的空间频率解耦，避免高频被洗白或低频毁坏面部结构 | 利用实时对手分布追击当前样本最脆弱信道，并用梯度投影消除多信道相互抵消 |
| **理论与公式亮点** | 轨迹级极小极大常和均衡 + 有限样本 Hoeffding 置信下界 | 微观 2D-MWU（代理×信道）+ 宏观频谱子空间极小极大均衡 | 统一了 DiffAIM 原版 `exp(1-score)` 权重的双重熵正则鞍点理论 |
| **查新撞车与审稿风险** | **低**：时间步与信道权重组合尚无博弈工作；需防窗口区间过大时策略区分度不足 | **中**：需明确与 ECCV 2026 MIRAGE（像素域静态 DWT）切割，且 LL 易受结构损失压制 | **低–中**：创新最强但实现精细；需验证 10 步内循环中 PCGrad+Gibbs 是否真正涨点 |
| **24G 显存与耗时（30图×5策略）** | **最优**（~15–18G，3–5h；非激活步跳过梯度计算） | **优**（~16–18G，4–6h；DWT 开销可忽略） | **良**（~17–20G，5–7h；需在 `img` 节点精确拆分反传） |
| **ICME 2027 (6页) 叙事紧凑度** | **极高**：直觉清晰，矩阵对比直观，消融与理论可轻松装入 6 页双栏 | 较高：需额外篇幅解释小波分带投影及与 MIRAGE 的对比 | 高：理论深度最佳，但方法部分需要严密推演，图表需兼顾内循环动力学展示 |
| **30 图生死验证判据** | 收益矩阵各纯策略呈现交叉占优（非单列支配），混合策略 $p^*$ 严格优于最佳纯策略及 `/All` | 低频/中频/高频策略在不同反制列上分化明显且不出现明显面部伪影 | 在线鞍点 + PCGrad 显著压过 `/All` 静态求和，且外层混合策略提升最坏情况 ASR |

### 5.2 下一步推进动作（对接 `00_WORKFLOW_SOP.md` Phase 1）

1. **独立审查定型（下一跳）**：依据工作流规范，直接将本文件 [03a_idea_candidates.md](file:///d:/idea/research_docs/03a_idea_candidates.md) 提交给 **`ccf-idea-reviewer`** 进行盲审式独立评估（检查各方案的假阳性创新、最容易被审稿人抓出的退化边界与是否踩中“2017 年 AIP 换皮”红线），从而在 3 套方案中锁定主推路线（或取核心耦合机制组成最终定稿方案 `03_roadmap_and_math.md`）。
2. **源码对齐与 30 图止损验证（12 月 2 日前）**：在选定主方案后，由 `ccf-experiment-designer` 设计 30 张图迷你收益矩阵实验表，由 `ccf-research-engineer` 按上文定位的精确文件与函数行号完成共享 `ddpm_inversion` 缓存与耦合代码改造，验证无伪影与混合策略严格占优。
