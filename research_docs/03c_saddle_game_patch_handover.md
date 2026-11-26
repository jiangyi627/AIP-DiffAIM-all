# SaddleGame-DiffAIM 方案修补、实证痛点重构与 `/ars-plan` 交接文档（v2.0 融合净化实测版）

* **文档版本**：v2.0（已融合 2026-11-26 `pre_robustness_report.md` 扩散流形净化实测数据）
* **目标与关键节点**：
  * **12 月 2 日**：30 张图生死验证硬性止损线；
  * **12 月 15 日**：中文大创申报书截稿（共用核心框架与实证数据）；
  * **12 月 30 日**：ICME 2027（CCF-B，6 页双栏，Multimedia Security, Privacy and Forensics 赛道）截稿。
* **前置状态**：`ccf-idea-reviewer` 已淘汰方案一（TrajGame-DiffAIM）与方案二（SpecGame-DiffAIM），唯一保留 **方案三（SaddleGame-DiffAIM）**；本交接文档完成 3 项致命隐患（`C-SG-01`、`C-SG-02`、`C-SG-03`）的概念排雷与实证驱动升级，供 ARS `/ars-plan` 最终定稿 `03_roadmap_and_math.md`。

---

## 一、前置实证痛点重构（基于 `pre_robustness_report.md`，$N=76$）

基于 76 张 DiffAIM 生成图（$512 \times 512$，目标图 `085807.jpg`，留出黑盒模型为 `IR152`）的本地实测，彻底修正了原方案的痛点定位，确立了论文最具冲击力的 **“非对称崩塌（Asymmetric Collapse）”** 实证动机：

### 1.1 核心实测数据摘要（留出黑盒 `IR152`）

| 反制条件 | $\cos(x', \text{tgt})$ | $\cos(x', \text{src})$ | FAR=0.01 (ISR / DSR / 双达标) | FAR=0.1 (ISR / DSR / 双达标) | PSNR / SSIM vs `src` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **无处理 (No Defense)** | 0.3105 | 0.0679 | **92.11%** / **80.26%** / **75.00%** | 100.00% / 59.21% / 59.21% | $26.07\,\text{dB}$ / 0.7802 |
| **常规像素滤波（强 JPEG Q=30/50、0.5x 缩放+压缩、模糊 $k=5$、噪声 $\sigma=10$）** | 0.3063–0.3093 | 0.0653–0.0687 | 90.79%–93.42% / 81.58%–84.21% / 76.32%–80.26% | 100.00% / 56.58%–61.84% / — | — |
| **SD v1.5 Img2Img (`strength=0.15`)** | 0.2759 | 0.1624 | 86.84% / **50.00%** / **46.05%** | 96.05% / **28.95%** / **27.63%** | $24.51\,\text{dB}$ / 0.7101 |
| **SD v1.5 Img2Img (`strength=0.25`)** | 0.2489 | 0.2044 | 81.58% / **36.84%** / **27.63%** | 94.74% / **10.53%** / **10.53%** | $23.73\,\text{dB}$ / 0.6799 |
| **SD v1.5 Img2Img (`strength=0.35`)** | 0.2193 | **0.2297** | 71.05% / **26.32%** / **18.42%** | 89.47% / **9.21%** / **9.21%** | $22.89\,\text{dB}$ / 0.6522 |

### 1.2 三大核心发现与立项动机升级
1. **常规像素级有损反制对 DiffAIM 基本失效**：强 JPEG（QF=30/50）、缩放二次压缩、高斯模糊与噪声均无法撼动 DiffAIM（4 模型平均 ISR 保持在 97.70%–98.36%，IR152 ISR 维持在 90.79%–93.42%）。**结论：必须放弃以“抵抗常规 JPEG/模糊/噪声”作为主痛点。**
2. **扩散流形净化直接击穿 DiffAIM，暴露“ISR 虚高、DSR 雪崩”的非对称失效**：
   * 仅施加极轻度净化（`strength=0.15`，PSNR 仍达 $24.51\,\text{dB}$），黑盒 IR152（FAR=0.01）的去识别率 **DSR 即从 80.26% 腰斩至 50.00%**；
   * 到 `strength=0.35` 时，DSR 暴跌至 **26.32%**（双达标率仅 **18.42%**，FAR=0.1 下更是跌至 **9.21%**），且 **$\cos(x', \text{src}) = 0.2297$ 已反超 $\cos(x', \text{tgt}) = 0.2193$**；
   * 甚至在生成期白盒代理模型上，MobileFace 的 DSR 也从 93.42% 崩塌至 11.84%（FAR=0.1 下直接归零 0.00%）。
3. **源码级病因明确**：DiffAIM 原文（Eq. 9）在 FR 特征空间中仅最大化目标相似度（拉近 $\text{tgt}$），推离源身份仅依赖 U-Net 中间层特征发散，未在 FR 空间显式压制源身份残留。因此，一旦外部流形净化器将图像拉回干净人脸流形，源身份特征便会剧烈反弹。

---

## 二、跨文献隐性撞车切割表（防审稿人狙击）

| 对比文献 | 既有核心机制 | 重叠度评估 | 论文明确切割点（一句话定位） |
| :--- | :--- | :--- | :--- |
| **WDP** (CVPR 2025) | 优化无条件嵌入以削弱扩散生成期**内部**的净化衰减 | **低**（仅当净化代理复用 SD UNet 时有擦边） | WDP 解决生成期**内部去噪衰减**；本文解决出图后**未知外部流形净化与复合反制**下的单图极小极大隐私下界，且代理完全脱离 SD 架构。 |
| **DiffPrivate** (PoPETs 2025) | 潜空间语义微调，将抗 DiffPure 作为伴生收益报告 | **无撞车** | 本文首次在免训练逆扩散引导中引入**在线对抗鞍点博弈与跨反制梯度冲突消解**，而非依赖被动潜空间抗性。 |
| **MIRAGE** (ECCV 2026) | 非扩散前馈网络 + DWT 低高频解耦抗 JPEG | **无撞车** | 已淘汰方案二，本文完全不涉及小波频域解耦；Related Work 归为“非扩散、单一抗压缩范式”。 |
| **DiffAIM** (ACM MM 2025) | 截断步内循环引导 + 无记忆代理加权 $w_i \propto \exp(1 - \text{Score}_i)$ | **中高（已通过修补 3 彻底切割）** | 将无记忆 Softmax 升级为**带历史状态的 KL 散度乘性权重更新（MWU）**，并补齐显式 FR 源身份抗反弹项与跨反制 PCGrad。 |
| **Wang et al.** (NeurIPS 2021) + **PCGrad** (NeurIPS 2020) | 像素域 $L_p$ 多变换单纯形极小极大攻击；多任务梯度冲突投影 | **中（必须显式引用切割）** | 显式引用并切割：本文将其拓展至**非凸潜扩散逆轨迹**，创新性提出 **VAE 解码截面单次反传拆分** 与 **单向感知梯度冲突保护**。 |

---

## 三、三大致命隐患修补与实证驱动升级

### 修补 1（解决 `C-SG-01`）：剥离冗余外层 LP 与空洞 Hoeffding 界 $\to$ 单图在线极小极大下界
* **动机重构**：批判 ICCV 2017 AIP 等传统离线混合策略仅保证“跨样本期望有效”，在社交平台确定性净化管线下，单张照片抽中偏科策略即导致身份泄露。本文将零和博弈**整体前移至单图逆扩散步内**，追求**单图确定性的最坏情况隐私下界（Single-Image Worst-Case Lower Bound）**。
* **结构简化**：**彻底删除**外层 LP 策略池抽签与空洞的 Hoeffding 统计界，消除“内循环全能导致外层退化为纯策略”的左右互搏。
* **表 1 定位升级**：保留博弈收益矩阵（表 1），但将**离线 AIP 风格混合纳什均衡（`scipy.optimize.linprog` 求得均衡值 $v^*$）**降格为强基线行，证明本文的在线单图鞍点策略 `SaddleGame-DiffAIM` 在最坏反制列上严格击败单信道策略、静态 `/All` 以及离线均衡 $v^*$。核心考核指标从“纯 ISR”升级为 **DSR（防源身份反弹）与双达标率**。

### 修补 2（解决 `C-SG-02` + 实证重配）：`img_leaf` 统一拓扑 + 异构轻量 BPDA 净化代理 + 重配强反制分支
* **解决计算图断裂与 Hook 污染**：所有 $M$ 个反制分支统一挂载于 VAE 解码像素节点 $I_t = \mathcal{D}(\hat{x}_0^t)$（代码中的 `img_leaf`）之后，彻底不触碰挂有 `AttentionStore` 钩子的 `ldm.unet`。
* **解决“自代理过拟合”**：生成期净化代理 $\mathcal{P}(\cdot)$ 采用**完全脱离 SD v1.5 架构的轻量像素域去噪操作**（如小步长加噪 + 双边滤波/全变分平滑/非局部均值组合），前向在 `torch.no_grad()` 下计算，反向采用 **BPDA（直通估计器）** 将梯度无损传回 `img_leaf`；评测期则严格使用架构异构的 SD Img2Img（多步 DDIM）、DiffPure 或两阶段 FacePurifier。
* **根据实测重配 $M=4$ 强反制分支**：剔除已证实打不动 DiffAIM 的单一弱 JPEG/模糊/噪声，将 $M=4$ 个在线博弈分支精准聚焦于存在真实梯度冲突的强反制集合：
  1. $\mathcal{T}_1$：**Clean**（保底基础黑盒迁移与画质）；
  2. $\mathcal{T}_2$：**轻度净化代理**（BPDA 模拟低强度流形拉回，对应 `s=0.15`）；
  3. $\mathcal{T}_3$：**中重度净化代理**（BPDA 模拟强去噪/两阶段净化，对应 `s=0.25/0.35`）；
  4. $\mathcal{T}_4$：**重度复合几何/有损退化**（随机重裁剪缩放 + 强压缩，防止过拟合纯去噪而丧失几何稳健性）。

### 修补 3（解决 `C-SG-03` + 源身份反弹）：KL-MWU + 显式 DSR 推离 + 单向感知投影
* **修复无记忆香农熵漏洞**：将对手分布更新的静态香农熵改为相对上一迭代 $q^{(k-1)}$ 的 KL Bregman 散度，导出真正带历史状态的乘性权重更新（MWU），严格满足在线线性遗憾界 $O(\sqrt{N_a \ln M})$。
* **修复源身份反弹（DSR 崩塌）**：在每个反制分支的目标函数 $\ell_m$ 中显式加入代理 FR 特征空间的**源身份推离项**（拉近目标同时强推离源身份，可结合 GAMAN 饱和裕度设计），直接遏制净化后的 $\cos(x', \text{src})$ 反弹。
* **修复 Hinge-LPIPS 梯度拉扯**：在像素域完成多反制分支的 PCGrad 聚合后，增加 3 行代码的**单向半空间投影**，防止高权重 Hinge-LPIPS（权重 8）与攻击梯度在 10 步短内循环中互相抵消。

---

## 四、修订版核心数学公式块（供 `/ars-plan` 定稿校验）

在逆扩散截断时间步 $t \in [t_s, 1]$ 的内循环 $k = 1, \dots, N_a$ 中，由当前潜变量 $\hat{x}_t^{(k)}$ 估计干净潜变量 $\hat{x}_{0}^{t,(k)}$ 并单次通过 VAE 解码得到像素叶子节点 $I_t^{(k)} = \mathcal{D}(\hat{x}_0^{t,(k)})$：

### 4.1 抗源身份反弹的双目标分支效用（融入实测 DSR 痛点）
对第 $m \in \{1, \dots, M\}$ 个反制分支 $\mathcal{T}_m(\cdot)$，定义保护者在该信道下的多代理综合攻击效用 $\ell_m(I_t^{(k)})$（越大代表保护越强）：
$$\ell_m\!\left(I_t^{(k)}\right) = \sum_{i=1}^{N_m} w_i \left[ \cos\!\Big(f_i\!\big(\mathcal{T}_m(I_t^{(k)})\big),\, f_i(I_{\text{tgt}})\Big) - \lambda_{\text{src}} \cos\!\Big(f_i\!\big(\mathcal{T}_m(I_t^{(k)})\big),\, f_i(I_{\text{src}})\Big) \right]$$
其中 $f_i$ 为第 $i$ 个白盒代理 FR 模型，$\lambda_{\text{src}} > 0$ 控制源身份推离（DSR）权重（可在 `/ars-plan` 中进一步讨论是否对两项引入 GAMAN 饱和裕度截断 $\min(\cdot, \tau_{\text{margin}})$ 以防止过度推挤导致面部伪影）。

### 4.2 图像域 BPDA 净化代理算子
对于非扩散异构轻量去噪代理 $\mathcal{P}_m(\cdot)$（$m \in \{2, 3\}$），通过停止梯度算子 $\operatorname{sg}(\cdot)$（PyTorch 中为 `.detach()`）构造直通前向张量，确保计算图严格挂接于 $I_t^{(k)}$：
$$\mathcal{T}_m\!\left(I_t^{(k)}\right) = I_t^{(k)} + \operatorname{sg}\!\Big(\mathcal{P}_m\!\big(I_t^{(k)}\big) - I_t^{(k)}\Big)$$

### 4.3 基于 KL 散度的在线镜像下降（对手 MWU 更新）
虚拟识别器在概率单纯形 $\Delta^M$ 上选择最难攻克的反制分布 $q^{(k)}$，最小化保护者期望效用并施加相对 $q^{(k-1)}$ 的 KL Bregman 散度正则：
$$q^{(k)} = \arg\min_{q \in \Delta^M} \left\{ \sum_{m=1}^{M} q_m \, \ell_m\!\left(I_t^{(k)}\right) + \frac{1}{\eta_q} D_{\text{KL}}\!\big(q \,\|\, q^{(k-1)}\big) \right\}$$
其精确闭式解为带状态记忆的乘性权重更新（MWU）：
$$q_m^{(k)} = \frac{q_m^{(k-1)} \exp\!\big(-\eta_q \, \ell_m(I_t^{(k)})\big)}{\sum_{l=1}^{M} q_l^{(k-1)} \exp\!\big(-\eta_q \, \ell_l(I_t^{(k)})\big)}$$
（初始化 $q^{(0)} = (\frac{1}{M}, \dots, \frac{1}{M})$，或沿用上一时间步 $t+1$ 的终态 $q_{t+1}^{(N_a)}$ 实现跨步热启动。）

### 4.4 像素域跨反制 PCGrad 聚合与单向感知冲突保护
对每个分支在像素节点 $I_t^{(k)}$ 上独立求局部梯度 $g_m = \nabla_{I_t^{(k)}} \ell_m(I_t^{(k)})$（仅穿过轻型 FR 模型，4 张 $512 \times 512$ 梯度总显存仅约 $12.6\,\text{MB}$）：
1. **跨反制 PCGrad 投影**：若任意两分支梯度存在负内积 $\langle g_m, g_n \rangle < 0$，则投影消除冲突分量：
   $$\tilde{g}_m \leftarrow \tilde{g}_m - \frac{\langle \tilde{g}_m, g_n \rangle}{\|g_n\|_2^2 + \varepsilon} g_n$$
   按当前对手分布加权合成攻击梯度：$g_{\text{atk}} = \sum_{m=1}^{M} q_m^{(k)} \tilde{g}_m$。
2. **单向感知半空间投影**：计算原版 Hinge-LPIPS 感知损失在像素域的下降梯度 $g_{\text{lpips}} = -\nabla_{I_t^{(k)}} \mathcal{L}_{\text{lpips}}(I_t^{(k)}, I_{\text{src}})$。仅当 $\langle g_{\text{atk}}, g_{\text{lpips}} \rangle < 0$ 时，剔除攻击梯度中破坏视觉保真度的分量：
   $$g_{\text{atk}}' = g_{\text{atk}} - \frac{\langle g_{\text{atk}}, g_{\text{lpips}} \rangle}{\|g_{\text{lpips}}\|_2^2 + \varepsilon} g_{\text{lpips}}$$

### 4.5 单次 VAE + U-Net 链式反传
将保护后的聚合攻击梯度 $g_{\text{atk}}'$ 与感知梯度合并，通过 `I_t.backward(g_total_img)` **严格仅执行 1 次**穿透 VAE 解码器与 U-Net 的链式反传，并叠加原版 U-Net 结构正则与语义发散梯度更新潜变量 $\hat{x}_t$，完全守住 24G 显存与单卡耗时预算。

---

## 五、升级版表 1 结构与 12 月 2 日（30 图）生死验证判据

### 5.1 表 1（博弈收益矩阵与单图下界验证）设计
* **行（保护策略）**：
  1. 原版 `DiffAIM`（基线）；
  2. 单信道特化策略（`/Clean+DSR`、`/LightPur`、`/HeavyPur`、`/GeomComp`）；
  3. 静态均权 `/All`（无 MWU、无 PCGrad）；
  4. **离线 AIP 风格混合纳什均衡（`scipy.optimize.linprog` 在上述纯策略上求得的理论最优均衡值 $v^*$，作为博弈强基线）**；
  5. **Ours（`SaddleGame-DiffAIM`）**。
* **列（异构黑盒反制）**：Clean、SD Img2Img（`s=0.15`）、SD Img2Img（`s=0.25`）、SD Img2Img（`s=0.35`）、DiffPure / FacePurifier（主实验补齐）、重度复合退化（Crop+Resize+JPEG Q=30）。
* **核心指标**：留出黑盒 `IR152` 在 `FAR=0.01`（及 `FAR=0.1`）下的 **DSR、双达标率（ISR & DSR）** 与 **最坏反制列下界（Worst-Case Min）**。

### 5.2 12 月 2 日 30 张图（`00000`–`00029`）硬性止损判据
在 30 张 CelebA-HQ 子集上，同时满足以下 3 条即宣告 Idea 成立，立刻切入 Phase 2 全量跑数：
1. **实质性逆转扩散净化 DSR 崩塌**：在 `IR152`（`FAR=0.01`）下，相比原版 DiffAIM（`s=0.15` DSR 50.00%、`s=0.35` DSR 26.32%），`SaddleGame-DiffAIM` 在 `s=0.15` 与 `s=0.35` 净化下的 **DSR 绝对提升均 $\ge +15\%$**（目标将 `s=0.35` 下的 DSR 从 26% 区间拉升至 45%–60%+，且双达标率同步显著跃升）；
2. **最坏列严格占优**：`SaddleGame-DiffAIM` 在所有评测反制列上的**最坏情况双达标率 / DSR** 严格高于所有单信道纯策略、静态均权 `/All` 以及离线 LP 均衡值 $v^*$；
3. **无伪影画质守底线**：Clean 生成图与原图的平均 $\text{PSNR} \ge 25.0\,\text{dB}$、$\text{SSIM} \ge 0.75$（接近原版 DiffAIM 的 $26.07\,\text{dB}$ / 0.7802），肉眼无明显面部色斑或五官畸变。

---

## 六、可直接复制给 Antigravity（ARS `/ars-plan` 新对话）的交接指令

> **操作提醒**：请在 Antigravity 中**新开一个干净的对话窗口**（切勿复用之前跑 `CCFA-Skills` 的窗口），粘贴以下指令：

```text
请启用 ARS 的 `/ars-plan` 模式。先阅读 `research_docs/01_memo_and_novelty.md`、`research_docs/pre_robustness_report.md` 以及最新版交接文档 `research_docs/03c_saddle_game_patch_handover.md`。

我们已经通过 76 张 DiffAIM 生成图的实测证实：常规像素滤波（JPEG/模糊/缩放/噪声）几乎打不动 DiffAIM，但 SD v1.5 Img2Img 流形净化直接打穿了 DiffAIM，暴露出“ISR 虚高、DSR 雪崩”的非对称失效（黑盒 IR152 在 FAR=0.01 下 DSR 从 80.26% 暴跌至 50.00% @ s=0.15 和 26.32% @ s=0.35，此时 cos(x', src)=0.2297 已反超 cos(x', tgt)=0.2193）。

基于 `03c_saddle_game_patch_handover.md` 中的三大隐患修补与实证升级，请用苏格拉底问答方式，分 3～4 轮（每次只问我 2 个最核心的决策问题，等我确认后再推进）帮我最终锁死以下 4 项内容，并最终落盘写入 `research_docs/03_roadmap_and_math.md`：
1. 核心 Claim 与理论边界：明确“单图在线极小极大下界”的严谨数学表述（基于在线镜像下降/MWU 遗憾界，避免越界宣称）；
2. 分支效用 \ell_m 与反制代理定稿：锁定显式源身份推离权重 \lambda_{src}（是否加 GAMAN 饱和裕度截断），以及 M=4 个图像域分支（特别是架构无关的轻/重度 BPDA 去噪代理）的具体 PyTorch 算子定义；
3. 梯度聚合与源码接口：确认 KL-MWU 热启动方式、像素域 PCGrad + 单向 Hinge-LPIPS 投影的执行顺序，以及与 DiffAIM 原版 U-Net 结构/语义损失的耦合接口；
4. 12 月 2 日 30 图生死验证协议与 12 月 15 日大创 / 12 月 30 日 ICME 评测对齐细节。
```