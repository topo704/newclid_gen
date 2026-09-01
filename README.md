# Newclid 数据生成侧

本目录用于围绕 Newclid 符号求解器构造几何数据集，不是独立的交互式解题入口。

生成流程如下：

`DSL 问题 + 视觉提示 → Metric 构型/校验 → DDAR 符号闭包 → prove/compute 数据样本`

## 单题调用

在 `newclid` 目录下运行：

```powershell
python script/run_hybrid_generation.py `
  --dsl <problem_dsl.txt> `
  --visual-hints-json <visual_hints.json> `
  --output-root <output_root> `
  --run-id <run_id>
```

脚本读取 DSL 和点坐标/可见线段等视觉提示，调用符号求解器进行多轮推理与状态展开，并在输出目录中保存中间状态、证明样本和计算样本。

默认使用 `default_configs/unabridged_rules.txt`。可通过 `--closure-mode`、`--closure-max-rounds`、`--prove-predicate`、`--no-metric-build` 和 `--render` 调整生成过程。

## 批量调用

按题目列表顺序批量生成，并将汇总报告写入 `doc` 目录：

```powershell
python script/run_hybrid_batch.py `
  --input-root D:\python_project\datasheet\final_dsl_0829 `
  --problems-file D:\python_project\datasheet\final_dsl_0829\problems_sorted_by_visible_lines_then_points.txt `
  --doc D:\python_project\datasheet\final_dsl_0829\doc\hybrid_report.md `
  --run-id <run_id> `
  --workers 3 `
  --process-timeout 1800 `
  --initial-timeout 900 `
  --round-timeout 600 `
  --render-timeout 1800 `
  --no-base-replay `
  --max-depth 5 `
  --max-nodes 256 `
  --max-children-per-node 8 `
  --closure-mode multi_round `
  --closure-max-rounds 24
```

默认配置：渲染开启（`--render`，由批处理脚本自动传入），Base Replay 关闭（`--no-base-replay`），并发数为 3。可用 `--problems-start-line` 和 `--problems-end-line` 按一基行号截取题目列表区间。
