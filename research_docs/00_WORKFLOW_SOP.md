# Gemini × Antigravity 协同作战清单（CCFA-Skills + ARS 融合版）

本清单专为**同时上传到 Antigravity 与 Gemini** 设计，基于当前项目状态（24G 显存、DiffAIM 底座已跑通、查新锁定方向 A、**2026 年 12 月 2 日止损节点**、**2026 年 12 月 30 日 ICME 2027 截稿** + 同步中文大创申报书），将 **CCFA-Skills**（计算机顶会专精）与 **ARS**（综合学术严谨性与防幻觉专精）按阶段互补切分，避免双技能库规则冲突。

## 一、核心角色与双技能库分工矩阵

> **防冲突铁律**：**切勿在 Antigravity 的同一次对话中同时激活 CCFA-Skills 和 ARS 的全套规则**。两套技能库按阶段“接力上场”：工程、顶会叙事与制图交给 **CCFA-Skills**；逻辑苏格拉底拷问、防 AI 科研幻觉门控、引用忠实度核查与中文大创转写交给 **ARS**。

| 维度 | **Antigravity（主战场：执行与代码/稿件闭环）** | **Gemini（参谋部：文献库、战略把关与交叉质检）** |
| :--- | :--- | :--- |
| **核心定位** | 读写 DiffAIM 源码、执行 24G GPU 脚本、维护 LaTeX 工程、运行技能链 | 挂载《12 篇调研》《查新报告》《备忘录》《DiffAIM 复现报告》，脱离代码细节做独立复核与大创转写 |
| **CCFA-Skills 主场** | `ccf-idea-optimizer` / `ccf-idea-reviewer`（CS 顶会故事线）<br>`ccf-experiment-designer` / `ccf-research-engineer`（改代码、跑消融）<br>`ccf-visual-composer` / `ccf-paper-writer` / `ccf-humanization`（画图与 6 页双栏成文） | 复核 Antigravity 产出的公式与故事线是否踩中“2017 年 AIP 换皮”红线，核对与 12 篇文献的差异化壁垒 |
| **ARS 主场** | `/ars-plan`（苏格拉底式拷问论文论证结构）<br>`academic-pipeline`（Stage 2.5 / 4.5 防幻觉与漏洞门控）<br>`academic-paper`（引用锚点与 `ARS_CLAIM_AUDIT` 核查、Word 导出）<br>`academic-paper-reviewer`（独立盲审） | 承担“人类在环（Human-in-the-loop）”的外部裁判角色，结合原始 PDF 抽查引用声明是否属实，同步产出中文大创申报书 |

## 二、双端共享文件规范（保持记忆同步）

在 Antigravity 的 DiffAIM 项目根目录下建立 `research_docs/`，每次阶段切换时，只需把带 `★` 的文档同步上传或更新到 Gemini 笔记本来源即可：

* `research_docs/00_WORKFLOW_SOP.md` ★（本清单，五周总作战指南，双端置顶）
* `research_docs/00b_idea_generation_sop.md` ★（Phase 1 专属的 Idea 生成与定型 4 步执行手册）
* `research_docs/01_memo_and_survey.md` ★（《项目决策备忘录》+《12 篇调研》+《精准查新报告》）
* `research_docs/02_diffaim_repro.md` ★（DiffAIM 24G 复现报告与基线数据）
* `research_docs/03_roadmap_and_math.md` ★（定稿的内生耦合技术路线与数学公式）
* `research_docs/04_exp_plan_and_results.md` ★（实验协议、30 张图生死验证结果、完整 3 张核心表数据）

## 三、五周阶段化协同操作清单（11.25 – 12.30）

### Phase 1：底座锁定、内生耦合定型与生死验证（11.25 – 12.02，硬性止损线）

**阶段目标**：锁定无伪影底座（DiffAIM 或兜底 WDP）；敲定“博弈策略 $\times$ 扩散采样内生耦合”公式；跑出 30 张图迷你收益矩阵，验证混合策略严格占优。

1. **[Gemini] 复现诊断与初步发散**
   * **动作**：将《DiffAIM 复现报告》存入笔记本，在 Gemini 新开对话，基于复现痛点与查新结论，构思 2 套**博弈策略与 DiffAIM 截断步引导内生耦合**的方案（降维吸收可微 JPEG/模糊/轻量去噪免疫 + GAMAN 裕度损失）。
   * **交付**：初步方案草稿。
2. **[Antigravity + CCFA-Skills] 代码落地性评估与定型**
   * **调用技能**：`ccf-idea-optimizer` $\rightarrow$ `ccf-idea-reviewer`
   * **动作**：读取本地 DiffAIM 源码与初步方案，明确每个策略在代码里的具体参数化位置（如截断步内循环的免疫权重、扰动分布），并由 `ccf-idea-reviewer` 严查“是否沦为 2017 年换皮”。
   * **交付**：`03_roadmap_and_math.md`（同步给 Gemini 复核一次）。
3. **[Antigravity + ARS] 逻辑漏洞前置门控**
   * **调用技能**：ARS `/ars-plan`
   * **动作**：用苏格拉底对话模式过一遍 `03_roadmap_and_math.md`，确认“问题 $\rightarrow$ 洞察 $\rightarrow$ 博弈下界 $\rightarrow$ 证据”无逻辑断层。
4. **[Antigravity + CCFA-Skills] 改代码与 30 张图生死验证**
   * **调用技能**：`ccf-experiment-designer` $\rightarrow$ `ccf-research-engineer`
   * **动作**：在 DiffAIM 内循环写入可微免疫变换与裕度损失；在 30 张 CelebA-HQ 图像上跑出迷你收益矩阵（原版、`/JPEG`、`/Blur`、`/Purify`、`/All` $\times$ 对应反制），用 `scipy.optimize.linprog` 求解均衡。
   * **止损判定（12.02）**：若画面无伪影且混合策略严格优于单一策略，立刻进入 Phase 2；若 DiffAIM 伪影未解，立即切换 WDP。

### Phase 2：全量跑数与均衡求解（12.03 – 12.09）

**阶段目标**：在 24G GPU（必要时多卡并行）跑完完整测试集与核心收益矩阵。

1. **[Antigravity + CCFA-Skills] 冻结实验协议与批量跑数**
   * **调用技能**：`ccf-experiment-designer` + `ccf-research-engineer`
   * **动作**：严格按 ICME 最小可行协议（CelebA-HQ 500 张为主，FFHQ 200 张视算力补充），批量生成各子策略保护图，跑完 4 个黑盒 FR 模型（IR152、IRSE50、FaceNet、MobileFace）在压缩与净化反制后的 ASR 及 SSIM/PSNR/LPIPS。
   * **交付**：完整 **表 1（博弈收益矩阵与 Minimax 均衡表）** 原始 CSV 与日志。
2. **[Antigravity + ARS] Stage 2.5 实验完整性门控**
   * **调用技能**：ARS `academic-pipeline`（Stage 2.5 7-mode 阻塞检查）
   * **动作**：在跑基线前，强制核查是否存在代码 Bug 伪装成涨点（bug-as-insight）、数据泄漏、或评测脚本标准不统一的问题。

### Phase 3：基线对比、消融实验与数据审计（12.10 – 12.16）

**阶段目标**：补齐 ICME 所需的表 2、表 3，确保所有数字 100% 可复现。

1. **[Antigravity + CCFA-Skills] 跑齐基线与消融**
   * **调用技能**：`ccf-research-engineer`
   * **动作**：在完全相同的反制与黑盒评测脚本下，补齐核心开源基线（DiffProtect、原版 DiffAIM/WDP、1 个传统/GAN 基线），并跑完消融实验（Base $\rightarrow$ +GAMAN 裕度 $\rightarrow$ +免疫变换 $\rightarrow$ +博弈混合策略）。
   * **交付**：`04_exp_plan_and_results.md`（含完整表 1、表 2、表 3 真实数据，同步给 Gemini）。
2. **[Gemini] 实验结论提炼与大创转化准备**
   * **动作**：读取 `04_exp_plan_and_results.md`，提炼出 3 条最抓审稿人眼球的实证发现（例如：为何 `/All` 在有限步数下不如混合策略、在 FacePurifier 下的最坏情况提升幅度），同时把这套框架和结果整理成中文大创申报书的“研究内容与预期成果”大纲。

### Phase 4：ICME 6 页英文成稿、制图与大创同步撰写（12.17 – 12.23）

**阶段目标**：完成 ICME 6 页双栏 LaTeX 初稿、2 张核心图，并同步产出中文大创申报书初稿。

1. **[Antigravity + CCFA-Skills] 科研绘图**
   * **调用技能**：`ccf-visual-composer`
   * **动作**：绘制 **图 1（三层内生耦合博弈框架图）** 与 **图 2（压缩/净化前后人脸视觉保真对比图）**，确保数据图全部由真实 CSV/Python 脚本生成，可随时微调。
2. **[Antigravity + CCFA-Skills] 6 页双栏英文起草与去 AI 味**
   * **调用技能**：`ccf-latex-templates` $\rightarrow$ `ccf-paper-writer` $\rightarrow$ `ccf-humanization`
   * **动作**：严格按 ICME 6 页篇幅起草正文（第 1 页 Intro，第 2–3 页 Related Work + Method，第 4–5 页 Experiments，第 6 页 Conclusion + Ref），并用 `ccf-humanization` 去除机械枚举、防御性铺垫和内部工程措辞。
3. **[Gemini + ARS 辅助] 同步转写中文大创申报书**
   * **动作**：在 Gemini 中直接基于 `03_roadmap_and_math.md` 和 `04_exp_plan_and_results.md` 生成中文大创申报书正文；如需排版成 `.docx`，可在 Antigravity 中调用 ARS 的 `md-to-word` 工具导出。

### Phase 5：双库交叉审计、模拟盲审与提前提交（12.24 – 12.30）

**阶段目标**：消灭一切硬伤、引用幻觉与格式错误，最晚 **12 月 29 日** 完成提交。

1. **[Antigravity + ARS] 引用忠实度与全文防幻觉终审（ARS 最强项）**
   * **调用技能**：ARS `academic-paper`（开启 `ARS_CLAIM_AUDIT=1`）+ `academic-pipeline`（Stage 4.5 门控）
   * **动作**：逐条核查论文中引用的每一篇文献（尤其是 2017 博弈论原文、DiffAIM、WDP、FacePurifier、MIRAGE 等），杜绝“引用了真实论文但原论文并没说过这句话（L3 偏差）”以及虚构引用。
2. **[Antigravity + CCFA-Skills] 数值与投稿合规性核验**
   * **调用技能**：`ccf-integrity-auditor` $\rightarrow$ `ccf-submission-checker`
   * **动作**：核对正文文字描述的数字与表 1/2/3、图 1/2 是否 100% 一致，检查匿名化（双盲审稿要求）、页数超限与公式编号。
3. **[双端交叉模拟审稿]**
   * **Antigravity**：分别调用 `ccf-paper-reviewer`（偏 CS 顶会视角）与 ARS `academic-paper-reviewer`（偏学术严谨视角）各出一份独立审稿意见。
   * **Gemini**：把两份审稿意见和最终稿贴进 Gemini，结合原始调研快速判断是否需要微调表述；修改完毕后提前 24 小时提交 ICME 2027。

## 四、全程防翻车 4 条硬纪律

1. **绝不让 AI 虚构实验数据**：在任何写作和画图阶段，强制要求技能只能读取 `04_exp_plan_and_results.md` 和真实 CSV，缺失的数据必须保留 `TBD` 占位符。
2. **先审后改，角色隔离**：评审技能（`ccf-idea-reviewer` / `ccf-paper-reviewer` / ARS reviewer）只负责挑刺，不要让它一边审稿一边替你辩护改写。
3. **死守范围，拒绝蔓延**：12 月 30 日前只死磕 **方向 A 主线（Gap 1）**，方向 C（零妆容无目标躲避）仅在 12 月 16 日前主线全部跑完且有余力时再作为消融补加。
4. **单点同步，拒绝口述**：每次在 Antigravity 改完核心公式或跑出新表，第一时间更新 `research_docs/` 里的对应 `.md` 文件并同步到 Gemini 笔记本，绝不靠复制零碎聊天记录来对齐上下文。