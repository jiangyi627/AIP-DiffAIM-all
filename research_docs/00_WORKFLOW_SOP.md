# SaddleGame-DiffAIM 四端协同作战清单（CCFA-Skills v0.12.1 × ARS v3.24.5 融合版 v2.0）

* **文档路径**：`research_docs/00_WORKFLOW_SOP.md` ★（GitHub 私有仓库 × Antigravity × Codex × Gemini 全端置顶总作战手册）
* **更新日期**：2026-11-26（取代 11.25 初期草案，全面对齐 `03_roadmap_and_math.md` 定稿与最新工具链）
* **项目锁定状态**：
  * **核心方案**：`SaddleGame-DiffAIM`（`img_leaf` 单次 VJP 拆分 + $M=4$ 纯 GPU 异构代理 + 非对称双端饱和裕度 + 跨步热启动 Fixed-Share KL-MWU + 像素域 PCGrad + 死区感知单向 Hinge-LPIPS 投影）
  * **硬件与仓库**：本地 8G 编码/单测 + 云端 24G 单卡全 `fp32` 跑数（峰值显存 $14.5\text{--}16.8\,\text{GB}$）；私有仓库 `https://github.com/jiangyi627/AIP-DiffAIM-all`
  * **三大硬性死线**：**2026-12-02**（$N=30$ 配对子集止损验证线）、**2026-12-15**（中文大创申报书截稿）、**2026-12-30**（ICME 2027，CCF-B，6 页双栏截稿）

---

## 一、四端协同角色与双技能库分工矩阵

> **双技能库防冲突与启用铁律**：
> 1. **严禁在同一对话窗口中混用 CCFA-Skills 与 ARS 全套规则**，两套技能库严格按阶段“接力上场”：工程落地、顶会故事线、科研绘图与 6 页成稿交由 **CCFA-Skills（v0.12.1）**；逻辑拷问、实验完整性门控、L3 引用忠实度审计、多视角盲审与 Word 导出交由 **ARS（v3.24.5）**。
> 2. **CCFA-Skills 启用顺序**：所有 CCFA 任务默认遵循 `ccf-humanization` $\rightarrow$ `ccf-common` $\rightarrow$ 具体功能技能；且 **强制保持 v0.12.1 新增的「结果待填成稿」开关关闭**，严禁提前生成带假设数字的初稿。
> 3. **ARS 实证边界**：ARS 从不直接执行实验代码，外部（Codex / 24G 云卡）跑出的实验必须通过 Material Passport 的 `experiment_provenance[]` 登记并与论文主张对齐。
> 4. **Claude 额度精准配给**：Claude 仅作为“省额度高阶大脑”在 **4 个关键高价值节点**出手（`saddlegame.diff` 源码排雷、临界区调参诊断、ICME 6 页英文成稿/盲审、ARS 终审），**严禁用 Claude 调环境、改张量 shape 或跑常规脚本**。

| 作战终端 | 核心定位与算力/额度策略 | 挂载技能库与精确调用技能 | 专属职责边界 |
| :--- | :--- | :--- | :--- |
| **Codex**<br>*(主力工程与云端跑数)* | **高额度/主力写手**：负责全部 PyTorch 源码改造、单元测试、24G 云端批量生成与绘图脚本 | **CCFA-Skills（原生 `.codex-plugin`）**：<br>`ccf-research-engineer`<br>`ccf-experiment-designer`<br>`ccf-visual-composer`（数据图脚本）<br>`ccf-integrity-auditor`（CSV 数值核验） | 修改 `DiffAIM/` 核心算法源码；编写 `tests/` 单测；执行 24G 云端 30 图/500 图/200 图批量跑数；用真实 CSV/JSONL 生成曲线图；整理最终匿名化开源代码包。 |
| **Antigravity 常规模型**<br>*(评测基建与并发辅助)* | **高额度并发副手**：承担不碰核心算法的评测基建、切片基线与常规核查 | **CCFA-Skills**：<br>`ccf-experiment-designer`<br>`ccf-pipeline-orchestrator`<br>`ccf-submission-checker` | 独立切片计算 `DiffAIM_30` 五列精确基线；编写 `eval_30_matrix.py` 与 `scipy.optimize.linprog` 离线均衡求解脚本；核验投稿双盲脱敏与页数合规。 |
| **Antigravity Claude**<br>*(省额度战略大脑)* | **限量王牌大脑**：只打硬仗，严控调用次数，确保 12 月下旬英文写作与盲审额度充裕 | **ARS（v3.24.5）**：<br>`/ars-plan`（已完成）、`academic-pipeline`（Stage 2.5 / 4.5 门控）、`academic-paper`（`ARS_CLAIM_AUDIT=1`、`/ars-revision-coach`、`md-to-word`）、`academic-paper-reviewer`<br>**CCFA-Skills**：<br>`ccf-paper-to-exemplar`、`ccf-latex-templates`、`ccf-paper-writer`、`ccf-humanization`、`ccf-paper-reviewer` | ① 只读审查 `saddlegame.diff`（1 轮封顶）；② 若 12.02 落入临界区，读 $q^{(s)}$ 日志诊断调参；③ 撰写 ICME 6 页双栏英文正文并去 AI 味；④ 执行 ARS Stage 2.5/4.5 门控、L3 引用审计与双库独立盲审。 |
| **Gemini 笔记本**<br>*(参谋部与大创主力)* | **长上下文总控（零代码额度消耗）**：跨文献复核、防偏航监管、中文大创申报书主力 | 挂载全量 `research_docs/` 权威来源 + 原始论文 PDF + 学校官方大创模板 | 扮演 Human-in-the-loop 外部裁判；监督四端进度与三大死线；对照真实实验报告交叉核验审稿意见；主导 **12.15 中文大创申报书**全文起草与终稿润色。 |

---

## 二、共享工作区、Git 并发隔离与文档同步规范

### 2.1 文件级并发隔离契约（杜绝双代理写冲突）
本地 `D:\idea` 为四端共享工作区，并行执行时严格按文件边界锁死写权限：
* **轨道 A（Codex 专属写区）**：`DiffAIM/config.py`、`DiffAIM/main.py`、`DiffAIM/utils/proxy_channels.py`、`DiffAIM/utils/saddle_game.py`、`tests/test_saddlegame_unit.py`。
* **轨道 B（Antigravity 常规模型专属写区）**：`eval_30_matrix.py`、`research_docs/diffaim_30_baseline.md`（严禁触碰 `DiffAIM/` 目录）。
* **轨道 C（Antigravity Claude 只读审查区）**：仅读取 `git diff DiffAIM/ > saddlegame.diff` 与 `research_docs/`，不直接改写工程代码。
* **本地 $\leftrightarrow$ 云端同步流**：本地 `git add .` $\rightarrow$ `git commit -m "..."` $\rightarrow$ `git push` 至私有仓库 `AIP-DiffAIM-all` $\rightarrow$ 24G 云卡 `git pull` 跑实验 $\rightarrow$ 云端将 `.csv` / `.md` 报告 `git push` 回传。

### 2.2 核心文档资产清单（带 `★` 须同步至 GitHub 与 Gemini 笔记本）
* `research_docs/00_WORKFLOW_SOP.md` ★ — 本清单（v2.0 总作战手册，状态：**✅ 已更新**）
* `research_docs/01_memo_and_novelty.md` ★ — 赛道边界、查新切割与双死线备忘录（状态：**✅ 已归档**）
* `research_docs/02_diffaim_repro.md` & `research_docs/pre_robustness_report.md` ★ — $N=76$ 复现与流形净化击穿实证（状态：**✅ 已定稿**）
* `research_docs/03c_saddle_game_patch_handover.md` — 盲审三大隐患 `C-SG-01/02/03` 修补交接基线（状态：**✅ 已归档**）
* `research_docs/03_roadmap_and_math.md` ★ — 四轮 `/ars-plan` 定稿数学公式、源码契约与 ICME 6 页蓝图（状态：**✅ 唯一权威基准**）
* `research_docs/03d_progress_summary.md` — 阶段性工作进展汇总与技术路线图说明（状态：**✅ 已归档**）
* `research_docs/diffaim_30_baseline.md` ★ — $N=30$（`00000`–`00029`）五列精确配对基线（状态：**⏳ Phase 1 待产出**）
* `research_docs/04_exp_plan_and_results.md` ★ — 30 图止损日志、CelebA-HQ v1.0（保大创）与 FFHQ+异构净化 v2.0（保 ICME）全量实验表（状态：**⏳ Phase 2/4 待产出**）

---

## 三、五周阶段化协同作战清单（v2.0 | 11.26 – 12.30）

### Phase 0（已完成里程碑）：击穿摸底、方案盲审与数学定稿（11.25 – 11.26）✅
* 完成本地 8G 卡 $N=76$ 抗反制摸底，排除常规像素滤波伪痛点，实锤 SD Img2Img 流形净化下黑盒 `IR152` DSR 从 $80.26\%$ 暴跌至 $26.32\%$（$s=0.35$）的非对称崩塌机理。
* 完成 `ccf-idea-reviewer` 独立盲审（淘汰 TrajGame / SpecGame，胜出 `SaddleGame-DiffAIM`）及三大拒稿隐患修补。
* 完成 ARS `/ars-plan` 四轮苏格拉底决策，定稿 `03_roadmap_and_math.md`，并打通本地 `D:\idea` 至私有 GitHub 仓库 `AIP-DiffAIM-all` 的同步链路。

---

### Phase 1（当前执行）：双轨并发编码、Diff 排雷与 30 图生死验证（11.26 – 12.02，硬性止损线）

**阶段目标**：本地 8G 零租卡成本跑绿核心代码单测与 `DiffAIM_30` 配对基线；24G 云卡跑通 30 图迷你收益矩阵，核验 4 条硬性通关判据。

1. **[Codex + `ccf-research-engineer`] 轨道 A：核心算法 4 文件改造与本地单测**
   * **动作**：严格按 `03_roadmap_and_math.md` 第 3–4 节改造 `DiffAIM/config.py`、`DiffAIM/main.py`，新建 `DiffAIM/utils/proxy_channels.py`（$M=4$ 纯 GPU 代理）与 `DiffAIM/utils/saddle_game.py`（特征预缓存、双端饱和裕度、Fixed-Share KL-MWU、PCGrad、单向 LPIPS 投影）。
   * **本地 8G 验证**：编写并跑通假张量单测 `tests/test_saddlegame_unit.py`，确认四分支值域严格在 $[-1, 1]$ 无 `NaN/Inf`、`T2/T3` 梯度为恒等映射、`T4` 为非恒等空间重采样梯度、全零梯度输入无除零报错。
2. **[Antigravity 常规模型 + `ccf-experiment-designer`] 轨道 B（并发）：配对基线与矩阵汇总基建**
   * **动作**：不修改 `DiffAIM/` 源码，在根目录独立完成：① 切片本地已有的前 30 张原版图（`00000`–`00029`，目标图 `085807.jpg`，种子 `42 + idx`），零成本算出 `DiffAIM_30` 在 5 列反制下的留出黑盒 `IR152`（$\text{FAR}=0.01/0.1$）ISR / DSR / 双达标率与画质指标，写入 `research_docs/diffaim_30_baseline.md`；② 编写 `eval_30_matrix.py`，自动输出 5×7 收益矩阵、调用 `scipy.optimize.linprog` 计算离线均衡 $v^*$ 并自动判定 4 条通关线。
3. **[Antigravity Claude 只读] 轨道 C：1 轮极省额度源码级排雷**
   * **动作**：轨道 A 单测全绿后，本地执行 `git diff DiffAIM/ > saddlegame.diff`，仅花 1 轮 Claude 额度只读核查 4 项致命 Bug：① `J_latent` 中 `+ semantic_loss - structural_loss` 与原版梯度上升同向；② `img_leaf` 与分支代理权重 $w_{m,i}$ 完全 `.detach()` 断图；③ `T2/T3/T4` 值域转换无错位；④ `AttentionStore` 钩子零污染。
4. **[Codex + 24G 云卡] 30 图迷你收益矩阵验证与 12.02 分级止损**
   * **动作**：修完排雷项后 `git push`，24G 云卡 `git pull` 跑完 30 图迷你矩阵（原版、4 纯策略、`Static-All`、`SaddleGame-DiffAIM`），运行 `eval_30_matrix.py` 并记录每步 $q^{(s)}$ 与熵值轨迹、单图耗时（`s/img`）与峰值显存（`GB`）。
   * **12.02 硬性止损判定（留出黑盒 `IR152 @ FAR=0.01`）**：
     * **全通（立即冻结超参进 Phase 2）**：① Clean $\text{ISR} \ge 86.7\%$、双达标 $\ge \text{DiffAIM}_{30} - 3.34\%$、$\text{PSNR} \ge 25.0\,\text{dB}$ / $\text{SSIM} \ge 0.75$ / $\text{LPIPS} \le 0.055$；② 三档净化（$s=0.15/0.25/0.35$）DSR 绝对提升均 $\ge +15.0\%$、双达标提升均 $\ge +13.3\%$，且 $s=0.35$ 实现 $\overline{\cos}(x',\text{tgt}) > \overline{\cos}(x',\text{src})$；③ 5 列最坏列 DSR 与双达标严格击败原版、4 纯策略、`Static-All` 及离线均衡 $v^*$。
     * **临界区（画质达标但净化涨点 $+8\%\text{--}+14\%$ 或 $q^{(s)}$ 过早单峰饱和）**：由 Claude 读 $q^{(s)}$ 日志，在 $2 \times 2$ 微网格（$\lambda_{\text{src}} \in \{1.2, 1.5\} \times \eta_q \in \{0.5, 1.0\}$）做 12 小时定点校准。
     * **不可修复伪影（$\text{PSNR} < 24.0\,\text{dB}$ 且调小 $\epsilon$ 无效）**：触发兜底切换至 WDP。

---

### Phase 2：ARS Stage 2.5 完整性门控与 CelebA-HQ 主集批量跑数（12.03 – 12.09）

**阶段目标**：在全量烧卡前通过防科研幻觉门控；冻结超参跑完 CelebA-HQ 主集（200–500 张）核心表与消融，提前锁死大创实证数据。

1. **[Antigravity Claude + ARS `academic-pipeline`（Stage 2.5 门控）] 全量跑数前防幻觉体检**
   * **动作**：基于 30 图日志运行 ARS Stage 2.5 的 7 类 AI 科研失败模式阻断检查（严查实现 Bug 伪装涨点 `bug-as-insight`、捷径依赖、阈值/种子/配对口径泄露），并在 Material Passport 中登记初始 `experiment_provenance[]` 与配置 `repro_lock`（固定脚本 commit hash、超参与随机种子）。
2. **[Codex + `ccf-research-engineer`] 24G 云卡 CelebA-HQ 批量跑数（保 12.15 大创 + ICME 主表）**
   * **动作**：冻结超参，按 `03_roadmap_and_math.md` 第 5.3 节在 CelebA-HQ 主集（200–500 张）跑齐：
     * **表 1（博弈收益矩阵）**：原版、4 纯策略、`Static-All`、离线 LP 均衡 $v^*$、`SaddleGame-DiffAIM`；
     * **表 2（主对比，CelebA-HQ 部分）**：跨 4 黑盒 FR 模型（`IR152`、`IRSE50`、`FaceNet`、`MobileFace`）与主流基线（1 个 GAN/传统代表 + `DiffProtect` + `WDP` + `DiffAIM`），同步记录同硬件单图耗时（`s/img`）与峰值显存（`GB`）；
     * **表 3（全链条 6 行消融）**：含第 2 行关键防质疑对照 `DiffAIM + Larger λ_src=1.5 (Clean-only)`。
   * **交付**：`research_docs/04_exp_plan_and_results.md`（v1.0，附完整原始 CSV），同步推送至 GitHub 与 Gemini 笔记本。

---

### Phase 3：中文大创申报书定稿提交 & 异构净化环境前置（12.10 – 12.15，大创硬死线）

**阶段目标**：零算力挤占完成 **12 月 15 日中文大创申报书**提交，同时在云端完成 FFHQ 与重型净化器环境部署。

1. **[Gemini 笔记本主力] 中文大创申报书全文起草与数据对齐**
   * **动作**：在 Gemini 笔记本中挂载学校官方大创 Word 模板、`03_roadmap_and_math.md` 与 `04_exp_plan_and_results.md`（v1.0），严格复用 `[INSIGHT: contribution_claim]` 作者原话作为项目创新点母本，结合《SaddleGame-DiffAIM 整体技术路线图》与 CelebA-HQ 真实实证完成立项依据、研究内容、技术路线与预期成果定稿。
2. **[Antigravity + ARS `academic-paper`（`md-to-word` / Pandoc）] 规范排版与 `.docx` 导出**
   * **动作**：利用 ARS 文档格式化工具导出符合学校模板格式的 `.docx` 终稿，核查图表编号与公式显示，**12 月 15 日前正式提交**。
3. **[Codex 并发] 云端异构重型净化器与 FFHQ 环境前置**
   * **动作**：在云端提前配通 `FFHQ 200 张`测试集、像素域多步 `DiffPure` 与两阶段 `FacePurifier` 评测脚本，跑通 2 张图冒烟测试确保 12 月 16 日零卡顿开跑。

---

### Phase 4：跨库泛化补齐、科研制图与 ICME 6 页双栏英文初稿（12.16 – 12.23）

**阶段目标**：补齐 ICME 跨库与异构净化强证据；完成全部图表与 6 页双栏 LaTeX 初稿。

1. **[Codex + `ccf-research-engineer`] 补齐 FFHQ 与异构净化列**
   * **动作**：跑完 `FFHQ 200 张`跨库泛化以及表 1 / 表 2 中的 `DiffPure / 两阶段 FacePurifier` 评测列，汇总产出终版 `research_docs/04_exp_plan_and_results.md`（v2.0）并同步至 GitHub 与 Gemini。
2. **[Codex + Antigravity + `ccf-visual-composer`] 科研绘图（真实数据驱动）**
   * **动作**：严格按 `03_roadmap_and_math.md` 制作 3 组核心视觉资产：
     * **Fig. 1（右栏顶动机图）**：直观展示 Clean vs. 像素滤波 vs. 流形净化下 ISR 虚高与 DSR 雪崩的特征几何与视觉对比；
     * **Fig. 2（通栏方法架构图）**：单次 UNet+VAE 管线与 `img_leaf` 四分支在线博弈拓扑（采用 CCFA 三阶段方法图流程生成并微调）；
     * **$q^{(s)}$ 与香农熵 $H(q^{(s)})$ 跨步演化曲线**：严格由真实 JSONL/CSV 通过 Python 脚本生成可复现矢量图。
3. **[Antigravity Claude + `ccf-paper-to-exemplar` / `ccf-latex-templates` / `ccf-paper-writer` / `ccf-humanization`] 6 页双栏英文成稿**
   * **动作**：先用 `ccf-paper-to-exemplar` 吸收近两年 ICME / CVPR 隐私保护范文叙事节奏，再用 `ccf-latex-templates` 配置 ICME 6 页双栏模板；严格按 `03_roadmap_and_math.md` 第 6.1 节篇幅预算（Sec. 1 `1.0 页` / Sec. 2 `0.75 页` / Sec. 3 `1.75 页` / Sec. 4 `2.0 页` / Sec. 5 `0.5 页`）与三条理论安全红线起草英文初稿，并运行 `ccf-humanization` 清除机械枚举、防御性铺垫与内部工程黑话。

---

### Phase 5：双库交叉终审、L3 引用审计与提前提交（12.24 – 12.29，保 12.30 截稿）

**阶段目标**：消灭一切数值偏差、L3 引用歪曲与双盲格式硬伤，**12 月 29 日提前 24 小时完成 ICME 2027 提交**。

1. **[Antigravity Claude + ARS `academic-paper`（`ARS_CLAIM_AUDIT=1`）+ `academic-pipeline`（Stage 4.5）] 引用忠实度与零回归硬门控**
   * **动作**：开启 `ARS_CLAIM_AUDIT=1`，逐条核查精选 22–26 篇核心文献（含 Oh 2017 AIP、Wang 2021、PCGrad 2020、DiffAIM 2025、WDP 2025、DiffPrivate 2025、MIRAGE 2026 等）的 locator anchor，彻底清零 5 类 HIGH-WARN 阻断项（`claim-not-supported`、`negative-constraint-violation`、`fabricated-reference`、`anchorless`、`constraint-violation-uncited`）；同时运行 Stage 4.5 门控比对 `experiment_provenance[]`，确保无 `OVERSTATED` 夸大主张。
2. **[Codex + Antigravity + `ccf-integrity-auditor` $\rightarrow$ `ccf-submission-checker`] 数值一致性与投稿合规核验**
   * **动作**：逐字比对正文数值与 `04_exp_plan_and_results.md`（v2.0）真实 CSV、表 1–3 及图 1–2 的 100% 一致性；检查 ICME 双盲匿名化（清除作者、单位、GitHub 私有链接与本地路径）、公式编号与 6 页硬红线（若参考文献计入 6 页内，触发兜底压缩：Sec. 2 压至 `0.55 页`、Sec. 5 压至 `0.30 页`，预留 `0.65 页` 放 22–26 篇引用）。
3. **[双库独立盲审 + 三端最终收敛]**
   * **独立盲审（只读隔离）**：在两个全新干净窗口分别调用 `ccf-paper-reviewer`（CS 顶会视角）与 ARS `academic-paper-reviewer`（7 Agent 多视角：Journal-Fit + 3 动态审稿人 + 魔鬼代言人，严守只读约束）各出具一份苛刻审稿报告。
   * **裁决与定稿**：将两份报告与初稿发给 **Gemini** 结合原始调研快速过滤无效挑刺、锁定必改项 $\rightarrow$ 交由 **Claude**（配合 `/ars-revision-coach`）完成最后一轮精准修订 $\rightarrow$ **Codex** 打包匿名化补充材料代码 $\rightarrow$ **12 月 29 日完成提交**。

---

## 四、全程防翻车 6 条硬纪律

1. **零虚构数据与强制关闭“结果待填成稿”**：任何写作、制图与汇报只允许读取 `pre_robustness_report.md`、`diffaim_30_baseline.md`、`04_exp_plan_and_results.md` 与真实 CSV/JSONL；尚未执行的指标一律保留 `TBD`，严禁打开 CCFA v0.12.1 的「结果待填成稿」开关。
2. **文件隔离并发与 Git 存档纪律**：Codex 与 Antigravity 并发工作时严禁修改同一文件；每个可运行小节点必须先跑通本地单测再 `git commit && git push`，严禁带着未测 Bug 上 24G 云卡烧算力。
3. **Claude 额度红线纪律**：严禁让 Claude 干调环境、写重复脚本、修 PyTorch 语法报错等重体力活；所有代码审查统一通过导出单份 `saddlegame.diff` 以 1 轮对话解决，把核心额度留给 12 月下旬的 ICME 英文正文与双库终审。
4. **角色隔离与双技能库接力纪律**：评审类技能（`ccf-paper-reviewer` / ARS `academic-paper-reviewer`）严禁在同一窗口兼任改写；严禁在同一对话同时激活 CCFA 与 ARS 全套提示词。
5. **三条理论声称与局限性诚实红线**：正文与大创严守 `03_roadmap_and_math.md` 边界——原始侧仅称“非凸-凹在线鞍点引导轨迹”，对偶侧严格给出 Fixed-Share KL-MWU 切换无悔保证，泛化侧表述为“经验最坏情况表现”；Limitations 中诚实排除模型重训蒸馏（`FaceLinkGen`）与离散码本修复（`CodeFormer`）。
6. **单点同步纪律**：任何公式微调、超参校准或新实验表落盘，必须第一时间更新 `research_docs/` 对应 `.md` 文件并同步至 GitHub 私有仓库与 Gemini 笔记本，拒绝靠零散聊天记录传递上下文。