# SaddleGame-DiffAIM 阶段性工作进展总结

* **汇总时间**：2026-11-26
* **涵盖阶段**：DiffAIM 本地抗反制击穿摸底 $\rightarrow$ 方案隐患修补 $\rightarrow$ ARS `/ars-plan` 四轮定稿 $\rightarrow$ 技术路线可视化
* **关键时间节点**：
  * **2026-12-02**：30 张图配对子集硬性止损验证线
  * **2026-12-15**：中文大创申报书截稿
  * **2026-12-30**：ICME 2027（CCF-B，6 页双栏）截稿

---

## 一、已完成工作进展（按时间线梳理）

### 1. DiffAIM 本地抗反制击穿测试：排除伪痛点，挖出核心机理
在本地 8G 显卡上对已生成的 $N = 76$ 张 $512 \times 512$ DiffAIM 图像（目标图 `085807.jpg`，留出黑盒模型 `IR152`）完成了两轮反制摸底，产出 `research_docs/pre_robustness_report.md`：

* **排除常规像素滤波（避开伪痛点）**：在强 JPEG（$\text{QF}=30/50$）、$0.5\times$ 缩放+二次压缩、高斯模糊（$k=5$）与高斯噪声（$\sigma=10$）下，4 模型平均 ISR 仍维持在 $97.70\%\text{--}98.36\%$，黑盒 `IR152` ISR 维持在 $90.79\%\text{--}93.42\%$，证实传统像素滤波无法击穿 DiffAIM。
* **实锤流形净化击穿与“非对称崩塌”现象**：开启 `--run_purify`（SD v1.5 Img2Img，$\text{strength} = 0.15 / 0.25 / 0.35$）后，DiffAIM 隐私保护全面崩盘：
  * 极轻度净化（$s=0.15$，PSNR $24.51\,\text{dB}$）即把 `IR152`（$\text{FAR}=0.01$）的去识别率 DSR 从 **$80.26\%$** 腰斩至 **$50.00\%$**；
  * 到 $s=0.35$ 时，`IR152` DSR 暴跌至 **$26.32\%$**（双达标率仅 **$18.42\%$**），在 $\text{FAR}=0.1$ 下更是跌至 **$9.21\%$**，且源身份相似度 $\cos(x', \text{src})$ 从 $0.0679$ 剧烈反弹至 $0.2297$，反超目标相似度 $\cos(x', \text{tgt})$（$0.2193$）；
  * 白盒代理同样失守，`MobileFace` 在 $s=0.35$ 下 DSR 跌至 $11.84\%$（$\text{FAR}=0.1$ 下直接归零 **$0.00\%$**）。

### 2. 方案融合与三大拒稿隐患修补
结合前期 Antigravity（`ccf-idea-reviewer`）盲审胜出的 **`SaddleGame-DiffAIM`** 与上述净化击穿实证，更新生成交接基准 `research_docs/03c_saddle_game_patch_handover.md`，一次性修补了 3 个致命审稿隐患：

* **修补 `C-SG-01`（防双层博弈左右互搏）**：砍掉高方差的外层 LP 抽签混编，将零和博弈完全前移至单图逆扩散步内，把 ICCV 2017 风格的离线混合均衡值 $v^*$ 转为表 1 中的强基线正面击败。
* **修补 `C-SG-02`（防计算图断裂与钩子污染）**：将全部反制代理分支统一挂在 VAE 解码后的剥离节点 `img_leaf` 下游，净化代理采用脱离 SD v1.5 的图像域去噪 + BPDA 直通估计器，兼顾零 `AttentionStore` 污染与防自代理过拟合。
* **修补 `C-SG-03`（防无记忆坍缩与 LPIPS 拉扯）**：将原版无记忆香农熵升级为带历史状态的 KL-MWU 乘性权重更新，叠加像素域 PCGrad 与单向 LPIPS 半空间投影。

### 3. ARS `/ars-plan` 四轮苏格拉底定稿：锁死数学公式、源码契约与双死线
在 Antigravity 中完成 4 轮人类在环决策，将全部理论、代码接口与实验判据正式落盘为权威基准文档 `research_docs/03_roadmap_and_math.md`：

* **第 1 轮（病因校准与理论红线）**：核实官方源码 `attack_utils.py` 已包含未净化域源推离项，将科学洞察精准升级为“强流形锚定下的非对称回弹 + 短内循环跨信道梯度冲突”；锁死三条理论安全红线，并确立跨 40 个活跃逆去噪步的 **Fixed-Share KL-MWU（$K=400, \gamma=0.05$）** 切换无悔保证。
* **第 2 轮（效用公式与 4 路纯张量代理）**：锁定 GAMAN 式非对称双端饱和裕度（$\lambda_{\text{src}}=1.5, \tau_{\text{tgt}}=0.65, \tau_{\text{src}}=-0.05$）治好 `FaceNet` 梯度劫持，并强制对代理权重 `.detach()` 修复原版显存滞留 Bug；针对 FR 入口 $512 \rightarrow 112$ 池化尺度陷阱，定型 4 个纯 PyTorch GPU 张量代理（`T1` 原图并取消 `diversity=5`、`T2` $128 \times 128$ 双边滤波 BPDA、`T3` $64/96$ TV+YCbCr 两阶段 BPDA、`T4` $0.85\text{--}0.95$ 中心偏置裁剪精确雅可比 + DiffJPEG STE）。
* **第 3 轮（源码耦合契约与 12.02 止损线）**：锁死 6 步执行契约——循环外预缓存源/目标特征（净减少 **$42.8\%$** FR 前向次数）、逐分支 `retain_graph=False` 即刻释放显存、固定种子 PCGrad（加 $\varepsilon=10^{-8}$ 防除零）、`lpips_eps=0.01` 死区感知单向投影，以及严格单次 VJP 反传穿透 VAE+UNet（$512 \times 512$ 全 `fp32` 峰值显存预计 **$14.5\text{--}16.8\,\text{GB} < 24\,\text{GB}$**）；同时锁死 12 月 2 日 $N=30$（`00000`–`00029`）严格配对子集的 4 条通关线，以及 **12.15 大创（CelebA-HQ 主集先行定稿）** 与 **12.30 ICME（补齐 FFHQ 与 DiffPure/FacePurifier）** 的算力解耦方案。
* **第 4 轮（贡献母本、局限性划界与 6 页版面）**：锁定作者原话贡献母本 `[INSIGHT: contribution_claim]`，明确划定威胁模型边界（诚实排除模型重训蒸馏 `FaceLinkGen` 与离散码本修复 `CodeFormer`），将单图耗时转为表 2 效率卖点，并锁死 ICME 2027 6 页双栏章节篇幅预算。

### 4. 技术路线可视化与通俗化对齐
基于定稿文档绘制了 `SaddleGame-DiffAIM 整体技术路线图`，并将全套核心概念（流形净化、BPDA、KL-MWU、PCGrad、单向 LPIPS 投影、单次 VJP）转化为通俗逻辑与速查表，确保后续与导师沟通及大创答辩能够清晰阐述。

---

## 二、当前核心资产与阶段状态

| 阶段 / 模块 | 核心产出文档 | 当前状态 |
| :--- | :--- | :---: |
| 前置击穿摸底 | `research_docs/pre_robustness_report.md` | 已完成 |
| 盲审与隐患修补 | `research_docs/03c_saddle_game_patch_handover.md` | 已完成 |
| 数学与源码总蓝图 | `research_docs/03_roadmap_and_math.md` | 已定稿 |
| 技术路线示意图 | `SaddleGame-DiffAIM 整体技术路线图` | 已完成 |
| **代码改造与 30 图止损验证** | `proxy_channels.py` / `saddle_game.py` / `main.py` 改造 | **下一步立刻启动（死线 12.02）** |

---

## 三、下一步行动计划（切入代码与实验阶段）

1. **新开 Antigravity 工程窗口**：切换至 `CCFA-Skills`，调用 `ccf-research-engineer`（与前面的 ARS 窗口隔离）。
2. **本地 8G 卡完成两项零租卡成本准备**：
   * 切片本地已有的前 30 张原版 DiffAIM 生成图（`00000`–`00029`），零成本重算并锁定 `DiffAIM_30` 在 5 列反制下的精确配对基线；
   * 按 `03_roadmap_and_math.md` 第四节契约完成 `config.py`、`proxy_channels.py`、`saddle_game.py`、`main.py` 的代码改造，并跑通四分支值域、BPDA 梯度与零梯度单元测试。
3. **24G 云卡跑通 30 图生死验证（12 月 2 日前）**：全部单元测试绿灯后上云，一晚跑完 30 图迷你博弈矩阵，对照 4 条硬性通关判据决定是否立即冻结超参进入 CelebA-HQ 全量跑数。