# Newclid 数据生成侧

本目录用于围绕 Newclid 符号求解器构造几何数据集，不是独立的交互式解题入口。

生成流程如下：

`DSL 问题 + 视觉提示 → Metric 构型/校验 → DDAR 符号闭包 → prove/compute 数据样本`

## 调用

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
