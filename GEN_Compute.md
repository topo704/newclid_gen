# Gen-Newclid Compute 数据集正向生成实施计划

本文档定义 `GenesisGeo/newclid` 第一阶段需要新增的 compute 类型数据生成逻辑。目标是先实现 Notion 文档「Newclid 跨代数域 Compute 数据集正向生成方案_0715」中的一轮 compute 样本发现、筛选和 base 回放验证。长链条状态分支树、多轮 compute、compute/prove 混合链路属于第二阶段，只在本文中预留接口，不在第一阶段实现。

## 1. 当前代码基础

### 1.1 已有能力

当前 `GenesisGeo/newclid` 中已经具备以下可复用基础：

- `interactive/session.py`
  - `COMPUTE_GOALS` 已覆盖 `lcompute`、`angle3_compute`、`sin_compute`、`cos_compute`、`tan_compute`、`scompute` 等 compute 目标。
  - `InteractiveSolverSession.run_goal(..., mode="auto")` 会根据 predicate 自动分流 compute/prove。
  - compute 运行时使用 `numeric_writeback=True`、`numeric_symbolic_feedback=False`，与当前 base 交互脚本一致。
- `numeric_solver.py`
  - `NumericGoalSolver.solve_goal()` 已实现多类 compute 目标。
  - compute 成功后会通过 `lconst`、`angle3_const/angle3_value`、`sconst` 等 statement 写回 dependency graph 和对应代数系统。
  - 失败 debug 中已有目标局部关系、未解符号、建议 next goal 等反馈字段。
- `data_generation/candidate_probe.py`
  - 已有 `CandidateWorkspace`、只读 probe、状态 fingerprint 检查、候选证明结果序列化。
  - 当前主要服务 `cong/angle3_eq/perp/eqratio`，没有 compute A/B 生成逻辑。
- `data_generation/cong_rounds.py`
  - 已有 construction-only DSL + visual hints 构建 solver、DDAR 初始闭包、轮次输出目录、probe 不污染检查、B 回灌、derived A 收集。
- `data_generation/state_fingerprint.py`
  - 已覆盖 `hyper_graph`、各 affine system、known values、residual pool、candidate caches、visible segments 等持久状态。

### 1.2 当前缺口

第一阶段缺少以下 compute 生成能力：

1. 没有从 construction-only DSL 正向枚举 compute 目标 A。
2. 没有全图跨域公式池 `N` 及公式 provenance。
3. 没有 `Length -> Trig/Angle`、`Angle -> Length`、`Length/Angle -> Area` 的分域干预实验。
4. 没有将候选 `(A, B_set)` 交给 base_newclid 独立回放验证的工具。
5. 没有记录 A 失败反馈、B 成功写回、A 再成功之间的结构化样本。

## 2. 第一阶段目标和非目标

### 2.1 目标

第一阶段只生成一轮 compute 样本：

```text
(S, A, feedback) -> B_set -> A_success
```

其中：

- `S` 是 construction-only DSL 经 DDAR 初始闭包后的 base 状态；
- `A` 是 compute 目标，且在 `S` 中按 base_newclid 逻辑必须失败；
- `feedback` 是 base_newclid 执行 A 失败时给出的结构化反馈；
- `B_set` 是一个或多个 compute 子目标；
- 每个 B 都必须被 base_newclid 严格符号求解成功并物化；
- 执行 B_set 后，A 必须被 base_newclid 严格符号求解成功；
- A 的成功必须能够追踪到 B_set 中至少一个物化常量或 statement。

### 2.2 非目标

第一阶段不做：

- 多轮状态树搜索；
- compute/prove 混合链；
- 让生成器增强 base 单目标求解能力；
- 将全图公式池直接写入 `ProofState`；
- 依赖浮点坐标、数值近似或增强全局求解作为正标签。

## 3. 状态定义

为了避免将生成器增强状态误认为 base 状态，第一阶段明确区分三类状态。

### 3.1 BaseProofState

`BaseProofState` 是真实 solver 状态，来自 construction-only DSL + visual hints + DDAR 初始闭包。它只包含 base 通过现有机制可见的事实和代数系统状态。

代码来源：

- 可复用 `data_generation/cong_pipeline._build_solver()` 或抽出更通用的 builder helper。
- 也可复用 `script/run_interactive_dsl_txt.py` 中 `build_solver_for_first_line()` 的参数语义。

### 3.2 DiscoveryState

`DiscoveryState` 是生成器只读分析状态，不直接写回 `ProofState`。它包含：

- `known_constants M`：从题干与 DDAR 闭包中收集到的严格常量；
- `domain_systems`：用于发现候选的 length/angle/area 线性系统快照；
- `cross_domain_pool N`：全图实例化的非线性跨域方程；
- `residual_pool`：替换 `M` 后仍未解决的方程；
- `provenance`：每个常量、方程、结构条件的来源链。

`DiscoveryState` 可以比 base 看见更多候选结构，但它只能用于提出候选 `(A, B_set)`，不能直接产生训练标签。

### 3.3 ReplayState

`ReplayState` 是 base_newclid 独立回放时的临时状态。由于 `newclid_pr_clean2` 和 `GenesisGeo/newclid` 包名都叫 `newclid`，不能在同一个 Python 进程中稳定同时 import 两份代码。第一阶段 base 回放优先使用 subprocess 调用：

```text
D:\python_project\DSL\newclid_pr_clean2\script\run_interactive_dsl_txt.py
```

每个候选至少执行两种回放：

1. `A_fail_replay`：从 fresh base 状态运行 A，确认失败并保存 feedback。
2. `B_then_A_replay`：从 fresh base 状态依次运行 B_set 和 A，确认 B_set 全部 strict success，随后 A strict success。

说明：`run_interactive_dsl_txt.py` 的失败目标可能运行 DDAR 或 goal-relevant theorem pass，从而改变持久 `ProofState`。因此第一阶段的验真应避免把 A 失败后的污染状态直接作为 B 的唯一前置状态。真正的数据 transcript 可以额外保存 `A_fail -> B_set -> A` 的连续交互结果，但核心标签判定以 fresh replay 为准。

## 4. 新增模块规划

### 4.1 `data_generation/compute_types.py`

新增一组轻量 dataclass，统一 compute 生成过程中的结构化对象。

建议类型：

```python
@dataclass(frozen=True)
class ComputeGoalSpec:
    tokens: tuple[str, ...]
    domain: Literal["length", "angle3", "trig", "area", "radius", "arc"]
    quantity_key: str
    display: str

@dataclass(frozen=True)
class FormulaInstance:
    formula_id: str
    domain: str
    equation: Any
    target_symbols: tuple[Any, ...]
    structural_dependencies: tuple[str, ...]
    source_statements: tuple[str, ...]
    metadata: dict[str, Any]

@dataclass(frozen=True)
class KnownConstant:
    symbol: Any
    value: Any
    domain: str
    statement: str | None
    source: Literal["premise", "ddar", "query", "discovery"]
    provenance_ids: tuple[str, ...]

@dataclass(frozen=True)
class ComputeCandidate:
    a_goal: ComputeGoalSpec
    b_goals: tuple[ComputeGoalSpec, ...]
    route: Literal["length_to_trig", "angle_to_length", "length_angle_to_area"]
    witness_formula_ids: tuple[str, ...]
    support_constants: tuple[str, ...]
    support_statements: tuple[str, ...]
    discovery_debug: dict[str, Any]
```

设计要求：

- 所有对象必须能 JSON 序列化。
- 不保存 `Statement`、`Dependency`、`Point` 这类绑定具体 `DependencyGraph` 的对象；需要保存时保存 tokens 或 `statement.to_str()`。
- `ComputeGoalSpec.tokens` 必须能由 `Statement.from_tokens(..., dep_graph)` 重建。

### 4.2 `data_generation/compute_symbol_map.py`

新增符号和 compute goal 之间的双向映射。

需要覆盖：

- `LEN__A__B` -> `lcompute A B`
- `ANG3__A__B__C` -> `angle3_compute A B C`
- `SIN__A__B__C` -> `sin_compute A B C`
- `COS__A__B__C` -> `cos_compute A B C`
- `TAN__A__B__C` -> `tan_compute A B C`
- `AREA__triangle__A__B__C` -> `scompute triangle A B C`

实现注意：

- 复用 `numeric_solver.py` 中已有 symbol 命名逻辑，避免重新发明不兼容的 symbol schema。
- 对 angle3 使用 `angle3_system.canonical_names()` 和 `symbol_for_points/symbol_for_names()` 的规范化结果。
- 三角函数 symbol 使用现有 `trig_symbol()` 相关实现。
- 对无法安全映射的 symbol，返回 `None`，不生成候选 B。

### 4.3 `data_generation/compute_state.py`

负责构建 `DiscoveryState`。

核心函数：

```python
def build_compute_discovery_state(proof, *, config: dict[str, Any]) -> ComputeDiscoveryState:
    ...
```

职责：

1. 从 `proof.dep_graph.hyper_graph` 收集严格常量 `M`。
2. 从 `proof.dep_graph.ar.length_system/angle3_system/area3_system` 导出 committed known values。
3. 收集现有 affine equations 和 residual equations。
4. 记录每个 known constant 对应的 statement/provenance。
5. 生成稳定 fingerprint，便于确认 discovery 过程不污染 base 状态。

常量收集规则：

- 只把 `export_known_values()` 视为严格 committed 常量。
- `export_feedback_known_values()` 只可用于 debug，不用于正标签发现。
- `lconst/l2const/angle3_const/angle3_value/sconst/sinconst/cosconst/tanconst` 必须记录 statement 来源。

### 4.4 `data_generation/compute_formula_pool.py`

负责全图方程展开和跨域公式实例化。

第一阶段建议先实现最小可验证公式集，再逐步扩大。

优先级 P0：

- 直角三角形 trig 定义：
  - `sin(angle) = opposite / hypotenuse`
  - `cos(angle) = adjacent / hypotenuse`
  - `tan(angle) = opposite / adjacent`
- 三角形正弦定理：
  - `a / sin(A) = b / sin(B)`
- 三角形余弦定理：
  - `a^2 = b^2 + c^2 - 2bc cos(A)`
- 三角形面积正弦公式：
  - `S = 1/2 * ab * sin(C)`

优先级 P1：

- 周长公式；
- 半径、圆周长、弧长、弧度量公式；
- 多边形分解面积公式；
- 平行四边形、矩形、梯形、菱形、风筝等面积公式。

每个 `FormulaInstance` 必须记录：

- `formula_id`
- 公式名称；
- 结构依赖，如 `triangle ABC`、`perp AB AC`、`circle O A B C`
- 方程中的全部 symbol；
- 每个 symbol 映射到的 compute goal；
- 可用于 replay 的 source statements。

### 4.5 `data_generation/compute_intervention.py`

实现 Notion 方案中的三类分域干预。

#### Length -> Trig/Angle

输入：`DiscoveryState S0`。

过程：

1. 只使用 length domain 可推出的新长度常量或简单比例表达式。
2. 将这些新值代入跨域公式池。
3. 若某个公式首次唯一解出 trig symbol，生成：
   - `A = sin_compute/cos_compute/tan_compute`
   - `B_set = 触发该公式所需的 lcompute`
4. 只有能证明角度分支唯一时，才把 trig 候选提升为 `angle3_compute`。

#### Angle -> Length

过程：

1. 只使用 angle3 domain 可推出的新 angle/trig 常量。
2. 代入正弦定理、余弦定理、直角 trig 公式。
3. 若首次解出 length symbol，生成：
   - `A = lcompute`
   - `B_set = angle3_compute/sin_compute/cos_compute/tan_compute`

#### Length/Angle -> Area

过程：

1. 使用面积相关公式实例。
2. 若新 length/angle/trig 常量使 area symbol 首次可解，生成：
   - `A = scompute`
   - `B_set = 触发面积公式所需 compute goals`

### 4.6 `data_generation/compute_support.py`

负责最小 witness support 追踪和候选消融。

第一阶段至少实现：

- 对每个候选保存触发 A 的公式 id；
- 保存公式代入前未知量集合、代入后未知量集合；
- 保留“一步闭合”样本：
  - 执行 B 前，公式中未知量包含 A 和 B；
  - 执行 B 后，只剩 A；
- 对 `B_set` 做简单子集消融：
  - 依次去掉一个 B，若 A 仍能 base replay 成功，则该 B 不是必要 B；
  - 最终保存 minimal 或 near-minimal B_set。

第二阶段再扩展到跨多公式、多步推导的完整 provenance graph。

### 4.7 `data_generation/compute_replay.py`

负责 base_newclid 回放验证。

建议实现 subprocess runner：

```python
def run_base_interactive_sequence(
    *,
    construction_dsl: str,
    goals: Sequence[str],
    visual_hints_json: Path,
    rules_path: Path,
    output_dir: Path,
    timeout: int,
    config_path: Path | None = None,
) -> BaseReplayResult:
    ...
```

实现方式：

1. 生成临时 input txt：
   - 第一行：`{construction_dsl} ? {goals[0]}`
   - 后续行：`? {goals[i]}`
2. 调用：
   - `python D:\python_project\DSL\newclid_pr_clean2\script\run_interactive_dsl_txt.py`
3. 解析 `summary_out.jsonl` 和 `llm_out.txt`。
4. 抽取每轮：
   - status；
   - parsed_goal；
   - conclusion；
   - raw_debug/numeric_debug；
   - new_facts；
   - inserted predicate；
   - strict_validation；
   - failure_code；
   - feedback text。

需要三种 replay：

```text
R1: [A]                     -> A 必须 blocked/failed
R2: [B1, B2, ..., Bk, A]     -> 每个 B solved，A solved
R3: [A, B1, B2, ..., Bk, A]  -> 生成真实 LLM transcript，可选但建议保存
```

R1/R2 用于标签判定，R3 用于训练样本最终对话轨迹。

### 4.8 `data_generation/compute_pipeline.py`

第一阶段主入口。

建议接口：

```python
def run_compute_candidate_pipeline(
    *,
    dsl_path: Path,
    visual_hints_json: Path,
    rules_path: Path,
    output_dir: Path,
    seed: int = 998244353,
    initial_timeout: int = 30,
    replay_timeout: int = 30,
    max_candidates: int | None = None,
    route_filter: set[str] | None = None,
    render_figures: bool = False,
) -> ComputeGenerationResult:
    ...
```

流程：

1. 校验 construction-only DSL。
2. 加载 visual hints，复用当前 `visual_hints.py`。
3. 构建 GenesisGeo solver，运行初始 DDAR 到 fixpoint。
4. 保存初始 `proof_state_fingerprint`。
5. 构建 `DiscoveryState S0`。
6. 实例化全图公式池 `N`。
7. 对每个 route 运行 intervention。
8. 生成候选 `(A, B_set)`。
9. 对候选执行 base replay。
10. 通过 replay 的候选写入 samples。
11. 输出 manifest 和统计。

### 4.9 CLI 脚本

新增：

```text
newclid/script/run_compute_generation.py
```

参数建议：

- `--dsl`
- `--visual-hints-json`
- `--rules`
- `--output-dir`
- `--seed`
- `--initial-timeout`
- `--replay-timeout`
- `--max-candidates`
- `--route length_to_trig --route angle_to_length --route length_angle_to_area`
- `--base-newclid-root`
- `--render-figures/--no-render-figures`

## 5. 输出目录结构

第一阶段输出建议：

```text
run_compute/
  manifest.json
  inputs/
    construction.dsl
    visual_hints.raw.json
    visual_hints.normalized.json
  initial_state/
    state_fingerprint.json
    known_constants.json
    formula_pool_summary.json
  discovery/
    formulas.jsonl
    interventions.jsonl
    candidates.jsonl
    rejected_candidates.jsonl
  replay/
    <candidate_id>/
      a_fail/
        input.txt
        summary.jsonl
        llm.txt
      b_then_a/
        input.txt
        summary.jsonl
        llm.txt
      transcript/
        input.txt
        summary.jsonl
        llm.txt
  samples/
    compute_samples.jsonl
  logs/
    pipeline.log
```

每个 sample 至少包含：

```json
{
  "sample_id": "...",
  "route": "angle_to_length",
  "a_goal": "lcompute A B",
  "b_goals": ["sin_compute A C B"],
  "feedback": {...},
  "feedback_text": "...",
  "a_fail_replay": {...},
  "b_replay": [...],
  "a_success_replay": {...},
  "witness_formula": {...},
  "support_constants": [...],
  "support_statements": [...],
  "base_newclid_script": "D:\\python_project\\DSL\\newclid_pr_clean2\\script\\run_interactive_dsl_txt.py",
  "gen_newclid_commit": null
}
```

## 6. 回放验收规则

候选必须全部满足：

1. `A_fail_replay` 中 A 失败，且失败不是 parse error。
2. `B_then_A_replay` 中 B_set 每个目标都 solved。
3. B 的 `numeric_debug.strict_validation` 不得为 false。
4. B 的结果必须有可物化 statement 或明确的 constant writeback。
5. B_set 后 A solved。
6. A 的 `numeric_debug.strict_validation` 不得为 false。
7. A 在 replay 中不能只依赖 coordinate fallback。
8. A 的 success debug、inserted facts、known constant delta 或 formula witness 必须能追溯到 B_set。
9. 如果 A 是 `angle3_compute`，必须通过唯一角度分支验证；否则只生成 trig compute。
10. 若去掉某个 B 后 A 仍成功，该 B 应从 minimal B_set 中删除。

## 7. 与现有代码的融合点

### 7.1 复用而不是改写

第一阶段尽量不改 `numeric_solver.py` 的求解能力。新增逻辑主要放在 `data_generation` 下：

- 新增 compute 发现和 replay 模块；
- 复用 `InteractiveSolverSession` 语义；
- 复用 `run_interactive_dsl_txt.py` 做 base 回放；
- 复用 `proof_state_fingerprint()` 做污染检查；
- 复用 visual hints 加载和 `_build_solver()`。

### 7.2 需要小改的现有文件

预计只需要小范围修改：

- `data_generation/__init__.py`
  - 导出 compute pipeline、result dataclass、核心类型。
- `data_generation/cong_pipeline.py`
  - 若 `_build_solver()` 当前过于 cong-specific，可抽成 `data_generation/solver_build.py`。
- `script/`
  - 新增 `run_compute_generation.py`。

### 7.3 可能需要谨慎补充的 solver debug

若 replay 难以判断 A 是否依赖 B，可能需要在 `numeric_solver.py` 中只增加 debug 字段，不增强求解能力：

- `used_known_constants`
- `used_support_equation_keys`
- `used_support_statements`
- `target_symbol`
- `inserted_constant_statement`

这些字段只服务追踪和筛选，不改变求解路径。

## 8. 实施顺序

### 阶段 A：基础设施

1. 新增 `compute_types.py`。
2. 新增 `compute_symbol_map.py`。
3. 新增 `compute_replay.py`，先只支持 subprocess 调用 base `run_interactive_dsl_txt.py`。
4. 新增最小测试：给定 construction DSL 和 goal list，能获得 R1/R2/R3 结构化 replay 结果。

完成标准：

- 能从 Python 调用 base script；
- 能解析 `summary.jsonl`；
- 能判断 solved/blocked 和 strict/non-strict。

### 阶段 B：DiscoveryState 和常量收集

1. 新增 `compute_state.py`。
2. 从 `ProofState` 收集 `M`。
3. 保存 known constants、equation system 摘要和 provenance。
4. 对 discovery 前后做 `proof_state_fingerprint` 检查。

完成标准：

- construction-only DSL 初始状态能稳定导出 `known_constants.json`；
- discovery 不改变 `ProofState` fingerprint。

### 阶段 C：公式池 P0

1. 新增 `compute_formula_pool.py`。
2. 实现 P0 公式：
   - right-triangle trig；
   - sine law；
   - cosine law；
   - triangle area sine formula。
3. 每条公式记录 structural dependencies 和 source statements。
4. 公式中的 symbol 必须能映射到 compute goal 或被标记为 unsupported。

完成标准：

- 对简单三角形能产生可读公式池；
- 公式实例可 JSON 序列化；
- 无法映射的 symbol 不会导致 pipeline 崩溃。

### 阶段 D：分域干预和候选生成

1. 新增 `compute_intervention.py`。
2. 实现 `length_to_trig`。
3. 实现 `angle_to_length`。
4. 实现 `length_angle_to_area`。
5. 新增 `compute_support.py` 做一步闭合筛选。

完成标准：

- 能输出 `candidates.jsonl`；
- 每个 candidate 都含 A、B_set、route、witness_formula；
- 候选生成过程不写入 `ProofState`。

### 阶段 E：Base replay 验证

1. 将候选交给 `compute_replay.py`。
2. 运行 R1/R2/R3。
3. 实现 strict symbolic 判定。
4. 实现 minimal B_set 消融。
5. 生成 `compute_samples.jsonl`。

完成标准：

- A 初始失败；
- B_set 成功；
- B_set 后 A 成功；
- 非 strict、coordinate fallback、parse error、非必要 B 均被过滤。

### 阶段 F：CLI 和集成

1. 新增 `script/run_compute_generation.py`。
2. 更新 `data_generation/__init__.py`。
3. 将输出目录、manifest、日志、异常处理对齐 `cong_rounds.py`。
4. 固定若干小规模 fixture 做回归测试。

完成标准：

- 命令行可对单题生成 samples；
- 所有中间产物可追踪；
- 失败候选有明确 rejected reason。

## 9. 测试计划

### 9.1 单元测试

- symbol <-> compute goal 映射：
  - length、angle3、sin/cos/tan、area。
- known constant 收集：
  - 只使用 committed known values；
  - feedback known values 不进入正标签。
- formula instance 序列化：
  - equation、metadata、dependencies 可 JSON 输出。
- one-step closure 判定：
  - B 前未知量 `{A, B}`；
  - B 后未知量 `{A}`。

### 9.2 集成测试

至少构造三类小题：

1. `Length -> Trig`
   - A: `sin_compute ...`
   - B: 相关 `lcompute`
2. `Angle -> Length`
   - A: `lcompute ...`
   - B: `angle3_compute` 或 `sin_compute/cos_compute`
3. `Length/Angle -> Area`
   - A: `scompute triangle ...`
   - B: length/trig compute

每类测试验证：

- A fresh replay 失败；
- B solved；
- A after B solved；
- 输出 sample 包含 witness formula；
- 去掉 B 后 A 不应成功。

### 9.3 污染检查

- Discovery 前后 `proof_state_fingerprint` 不变。
- 候选枚举顺序打乱后，候选集合一致。
- rejected candidate 不改变任何主状态。

### 9.4 Base 对齐测试

- 同一个 candidate 使用 `newclid_pr_clean2` subprocess replay。
- GenesisGeo discovery 只负责提出候选，不参与标签判定。
- 如果 base replay 与 GenesisGeo 内部判断不一致，以 base replay 为准并记录 mismatch。

## 10. 风险和处理

### 10.1 A 失败可能污染 replay 状态

处理方式：

- R1 和 R2 使用 fresh replay 分开执行。
- R3 只作为真实 transcript 保存，不作为唯一标签判定。

### 10.2 trig 不能唯一确定 angle

处理方式：

- 默认生成 `sin_compute/cos_compute/tan_compute`。
- 只有 angle branch 唯一时生成 `angle3_compute`。
- 角度唯一性必须能被 base replay 验证。

### 10.3 生成器公式比 base 更强

处理方式：

- 公式池只用于发现候选；
- sample 必须经过 base replay；
- base replay 失败则拒绝。

### 10.4 B_set 过大

处理方式：

- 第一阶段优先一步闭合；
- 对 B_set 做删除式消融；
- 保存 full_support 和 minimal_support 两套字段。

### 10.5 两份 newclid 包名冲突

处理方式：

- base 验证使用 subprocess；
- subprocess 显式设置 cwd 为 `D:\python_project\DSL\newclid_pr_clean2`；
- GenesisGeo pipeline 不在同一进程 import base package。

## 11. 第一阶段完成标准

第一阶段完成时必须满足：

1. `run_compute_generation.py` 可对 construction-only DSL 运行。
2. 能生成三类 route 的候选或明确说明无候选原因。
3. 每个 accepted sample 都有 R1/R2/R3 replay 记录。
4. 每个 accepted sample 都满足 A fail、B strict success、A after B strict success。
5. 每个 accepted sample 都有 witness formula 和 support constants/statements。
6. Discovery 和 candidate generation 不污染初始 `ProofState`。
7. 所有输出写入指定 output dir，不写入源码目录或输入目录。
8. 文档中的非目标仍未被引入，尤其不实现状态树长链和 mixed prove/compute。

## 12. 第二阶段预留接口

第一阶段类型和输出要为第二阶段状态树预留字段：

- `parent_node_id`
- `depth`
- `action_log`
- `state_fingerprint_before`
- `state_fingerprint_after`
- `replay_prefix_goals`
- `accepted_actions`

但第一阶段固定：

```json
{
  "parent_node_id": "root",
  "depth": 1,
  "action_log": ["A_fail", "B_set", "A_success"]
}
```

第二阶段再将 `ComputeCandidate` 和现有 prove candidate 统一为通用 `ActionCandidate`，并在状态树中进行分支探索。
