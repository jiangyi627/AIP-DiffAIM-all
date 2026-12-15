# 工作区阅读顺序与边界规则

## 1. 必读顺序（修改代码前严格按此顺序读取）
1. `research_docs/03_roadmap_and_math.md`（唯一权威基准，所有公式、代理与超参以此文件为最高优先级，重点阅读第 3–4 节）
2. `research_docs/00_WORKFLOW_SOP.md`（仅用于确认当前阶段与四端并发文件分工；若与 03 文档有超参或代理口径差异，一律以 03 文档为准）
3. 原版源码：`DiffAIM/config.py` -> `DiffAIM/utils/attack_utils.py` -> `DiffAIM/utils/attentionControl.py` -> `DiffAIM/main.py`

## 2. 禁止读取的历史与过程文档（避免旧方案与旧超参干扰）
- 忽略 `paper/`、`research_docs/01_*.md`、`research_docs/02_*.md`、`research_docs/03a_*.md`、`research_docs/03b_*.md`、`research_docs/03c_*.md`、`research_docs/pre_robustness_report.md`、`research_docs/route_review*.md`、`research_docs/r1_proxy_probe_report*.md`

## 3. 并发修改红线（轨道 A 专属）
- 仅允许修改/新建 `DiffAIM/` 下的核心代码与 `tests/test_saddlegame_unit.py`
- 严禁修改根目录评测脚本（如 `eval_*.py`）、`research_docs/` 文档，或擅自更改已锁定的超参数