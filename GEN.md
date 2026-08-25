# Gen-Newclid 数据生成符号求解器总纲

> 本文档是 `GenesisGeo/newclid` 后续数据生成改造的唯一总体设计大纲。实现细节、测试和其他说明若与本文冲突，以本文为准；确需改变本文所列边界时，应先更新本文，再修改代码。

## 1. 项目目标

在不增强 base_newclid 单目标求解能力的前提下，将当前 newclid 改造成用于发现训练样本的 gen_newclid。

gen_newclid 接收 construction-only DSL 和对应数值坐标，枚举数值 cache 中的候选几何关系。对每个候选，完全复用 base_newclid 的目标局部拓扑展开、方程选择、常量替换和代数消元逻辑：

1. 若候选目标的代数表达式已等价出现于本次局部展开的原始方程中，则将其判为重复项，不作为训练所需的中间关系；
2. 若目标表达式没有直接出现，但能由这些原始方程严格消元得到，则将候选记为有价值的中间关系 `B`；
3. 一轮候选验证结束后，将本轮全部 `B` 批量回灌 DependencyGraph，运行 DDAR 到 fixpoint，并把由此新增且依赖 `B` 的事实记为 `A`；
4. 重复多轮，形成 `B1 → A1 → B2 → A2 ...` 的长程依赖链；
5. 最终构造“题干 + 待证目标 A + base_newclid 求解 A 的失败反馈 → 必要中间计划 B”的训练样本。

## 2. 不可改变的能力边界

gen_newclid 与 base_newclid 对任意单个候选目标使用相同的求解边界。

- 不增加新的代数定理、消元算法或更强的方程求解器；
- 不建立 length、angle3、area3 之间新的全局闭包调度；
- 不穷举所有可推出的 affine 关系；只查询当前候选对应的目标关系；
- 不做全图拓扑方程池，也不向目标查询额外提供 base_newclid 不会选择的方程；
- 仍按 base_newclid 的逻辑围绕当前目标局部展开拓扑方程；
- 允许的变化仅是调度层变化：自动枚举多个目标、拒绝原始方程重复项、回灌已证明的候选并进行多轮迭代；
- 对 base_newclid 的必要修复应同时适用于普通单目标求解，不能只让 gen_newclid 获得更强能力。

因此，gen_newclid 可以通过多轮“候选发现—回灌—DDAR”得到 base_newclid 在原题单次求解中不会主动发现的中间关系，但不能依靠更大的单目标方程集合或更强的代数算法证明该关系。

## 3. 输入与候选集合

### 3.1 输入

- 不含 goal 的 construction-only DSL 文件；
- YOLO 提取结果 JSON：同时提供各点坐标和可见线段；
- 与 base_newclid 相同的定义、规则和求解配置。

输入接收和 JSON 兼容格式以 `newclid/script/run_interactive_dsl_txt.py` 中的 `load_visual_hints()` 及 `GeometricSolverBuilder.with_visual_segments()` 接线为基准：

- 可见线段从 `line_instances` 读取，单条线段兼容字符串或二元点名列表；
- 点坐标兼容 `point_coords`、`points_coords`、`point_coordinates`；
- 单点对象兼容 `name/label/point/id` 与 `x,y`、`coord`、`coords`、`position`；
- JSON 可以包含嵌套对象或列表，加载器应递归收集上述信息；
- 点名中的 `@...` 后缀按现有逻辑去除，再与 DSL 点名对齐；
- 重复可见线段按无向端点规范化去重。

gen_newclid 的新命令行接口应将该文件称为 `--visual-hints-json`，同时保留 `--visual-segments-json` 作为兼容别名。内部统一使用现有字段顺序的 `VisualHints(segments, point_coords)`，调用时优先使用具名字段，不再把点坐标和可见线段设计成两个互不关联的输入文件。

加载后必须校验 DSL 点名与 JSON 点名的映射，记录缺失点、额外点、非法坐标、退化线段和被去重线段。原始 YOLO JSON、规范化后的坐标/线段以及实际送入求解器的数值信息必须分别留档，不能静默覆盖原始输入。

空目标输入先正常运行 DDAR：`goals = []` 时 `check_goals()` 不会报告目标完成，DDAR 应持续匹配规则，直到没有新 statement 后按 fixpoint 停止。

### 3.2 直接枚举的数值 cache

第一版只直接枚举以下三类候选：

- `cong AB CD`；
- `angle3_eq A B C D E F`；
- `eqratio AB CD EF GH`。

候选由数值坐标产生，但数值成立只能用于召回，不能作为符号证明。最终接受必须通过严格的代数查询。

### 3.3 由基础关系和拓扑派生的谓词

以下关系不需要独立进行大规模 cache 枚举：

- `midp`：由已证明的 `cong` 加共线、顺序等拓扑条件判断；
- `angle_bisector`：由已证明的 `angle3_eq` 加共享顶点、共享射线等拓扑结构判断；
- `perp`：从 angle3 系统已经严格求出的 `90°` 角常量判断；
- `eqangle`：继续使用现有 `angle3_eq → eqangle` bridge，在满足其结构条件时交给 DDAR 消费。

派生谓词仍必须有完整依赖，不能仅凭数值坐标加入图中。

## 4. 状态模型

第 `i` 轮开始时的逻辑证明状态定义为：

```text
S_i = 原始 construction
    + 前 i-1 轮已接受并回灌的 B
    + DDAR 基于上述事实推导到 fixpoint 的全部事实
```

完整的数据生成状态为：

```text
G_i = (S_i, C_i, H_i)
```

- `S_i`：ProofState、DependencyGraph、符号和数值对象、已成立事实及现有代数状态；
- `C_i`：尚待处理的候选 cache 及候选状态；
- `H_i`：轮次、已接受的 `B`、新增 `A` 和跨轮依赖历史。

当前候选 goal、候选局部方程、临时求解缓存和调试日志不属于 `S_i`。候选 cache 的删除也属于生成调度状态，不是几何证明状态。

## 5. 候选目标的代数表达式

每个候选先转换为与现有系统一致的规范目标表达式：

- `cong AB CD`：`LEN_AB - LEN_CD = 0`；
- `angle3_eq ABC EFG`：`ANG3_ABC - ANG3_EFG = 0`，角表示按现有规范化逻辑处理；
- `eqratio AB/CD = EF/GH`：`(Q_AB - Q_CD) - (Q_EF - Q_GH) = 0`。

`eqratio` 必须支持直接查询“两个比例是否相等”，不能要求两个比例分别先求出常量值。目标相关的 length affine 关系仍按当前规则转换为 ratio-log 方程，并由相同的局部方程选择和消元逻辑参与证明。

## 6. 单个候选的严格验证流程

对候选 `g`，在冻结状态 `S_i` 上执行：

1. 按 base_newclid 的目标相关性逻辑，围绕 `g` 收集已有几何事实和代数记录；
2. 按 base_newclid 的逻辑进行目标局部拓扑展开；
3. 在任何消元、常量替换、residual 线性化或候选写回之前，保存本次提取的 `original_records`；
4. 将 `g` 转换为规范目标代数表达式 `E_g = 0`；
5. 使用现有 `_relation_expr_matches_record` 一类的规范等价检查，判断 `E_g` 是否与任一 `original_record` 相同，允许整体正负号和非零常数倍差异；
6. 若重复，则结果为 `duplicate`，不进入消元证明；
7. 若不重复，则完全复用当前求解流程执行常量替换、affine 消元、ratio message passing 和现有受控 residual 处理；
8. 只有系统能够严格推出 `E_g = 0` 时，结果才是 `proved`；否则为 `unproved`；
9. 记录证明所用方程、来源 dependency、局部拓扑依据和求解反馈，供后续样本追踪。

原始方程重复与消元所得关系必须严格区分。例如原始记录包含 `AB = 2·EF` 和 `EF = GH` 时，候选 `AB = 2·GH` 没有直接出现在原始记录中；如果现有消元逻辑能推出它，它属于有价值的推导关系，而不是重复项。

## 7. 候选隔离与局部工作区

### 7.1 核心原则

同一轮所有候选必须读取完全相同、冻结且只读的 `S_i`。任何候选的验证结果都不能改变本轮后续候选看到的事实或代数状态。

生产实现不对整个 `ProofState` 使用 `deepcopy`，也不采用“验证后逐项删除新增内容”的手工回滚。`ProofState` 中包含 Statement、DependencyGraph、matcher、代数缓存等循环引用和对象身份约束，整体深拷贝和不完整回滚都不可靠。

### 7.2 CandidateWorkspace

每个候选创建一次性局部工作区，至少包含：

- 候选 goal 及规范目标表达式；
- 目标相关的 `original_records`；
- 局部 length、angle3、ratio affine system；
- 局部 residual pool；
- 局部 known values、消元缓存和证明轨迹；
- 重复判定和最终验证结果。

工作区可以只读访问 `S_i` 中的事实、坐标、可见线段和已有关系，但不得写入：

- 主 `hyper_graph`；
- 主 `dep_graph.ar.length_system`、`angle3_system`、`ratio_system`、`area3_system`；
- 主 residual pool；
- matcher 和 algebraic emitted/cache 状态。

现有 closure 应增加明确的只读探测模式，例如 `persist=False` 或显式 `equation_sink=workspace`：

- 局部拓扑方程写入 workspace；
- residual 变成线性方程后只加入 workspace 的 affine system；
- 禁止候选验证路径调用 `Statement.add()`；
- 禁止把提取到的 affine 方程注册进主代数系统；
- 禁止在严格接受前将候选 goal 物化到 DependencyGraph。

这里的“residual 方程提升”只表示方程经常量替换后从非线性 residual 变成 affine 方程，不表示提升成全局方程。写入主代数系统应单独称为“持久方程注册”。

### 7.3 销毁而非回滚

候选验证后只返回可序列化结果，如候选 token、状态、规范方程 key、依赖 token 和证明轨迹。随后直接销毁 CandidateWorkspace；主 `S_i` 因从未被写入，无需刷新或回滚。

不得把工作区内部的 Statement 或 Dependency 对象直接留到主状态中，因为它们可能引用临时上下文。正式回灌时必须依据保存的 token 在主 DependencyGraph 上重新构造谓词和依赖。

### 7.4 隔离检查

每轮开始时为 `S_i` 计算状态指纹，每个候选结束后检查指纹不变。指纹至少覆盖：

- 规范化并排序后的 statement token；
- 各持久代数系统的 equation fingerprint；
- residual pool；
- visible segments；
- algebraic epoch 或等价版本标记。

测试环境另保留一个慢速“从 construction + 坐标 + 历史 B 重建完整 ProofState”的验证器，作为 CandidateWorkspace 的正确性 oracle，而不是生产枚举方案。

## 8. 一轮迭代与 cache 状态

一轮采用冻结读取、批量提交：

```text
DDAR fixpoint 的 S_i
    → 冻结 S_i
    → 独立验证 C_i 中的全部候选
    → 汇总本轮 proved B
    → 批量回灌 B
    → DDAR 运行到 fixpoint
    → 收集新增且依赖本轮 B 的 A
    → 形成 S_(i+1)
```

候选状态规则：

- `duplicate`：从 cache 删除，记录删除原因；
- `proved`：从 cache 删除，进入本轮待回灌集合；
- `unproved`：保留到下一轮，因为新回灌的 `B` 和 DDAR 新事实可能使其随后可证；
- 数值不稳定、退化结构或结构条件不合法：标记为 `invalid` 并删除。

同一轮不得“证明一个候选后立即回灌，再验证下一个候选”，否则结果会依赖 cache 枚举顺序，无法形成清晰的轮间深度。

## 9. B 回灌、A 收集与依赖链

本轮所有 `proved B` 汇总完成后，在主 DependencyGraph 上重新构造并批量加入：

1. 为每个 `B` 保存其代数证明依赖；
2. 基于 `cong`、`angle3_eq` 和严格角常量派生合法的 `midp`、`angle_bisector`、`perp` 等谓词；
3. 触发现有 bridge 和 DDAR；
4. DDAR 运行到没有新 statement；
5. 对比回灌前后的图，收集新增事实；
6. 仅将依赖祖先中包含本轮新 `B` 的新增事实标为候选 `A`；
7. 保存 `B → A` 的直接或传递依赖，避免仅凭时间先后建立错误因果关系。

下一轮若 `B2` 的证明使用了 `A1`，数据历史应显式记录：

```text
B1 → A1 → B2 → A2
```

终止条件包括：本轮没有新 `B`、没有依赖新 `B` 的有效 `A`、cache 为空，或达到明确的轮数/时间/候选预算。

## 10. 训练样本组装

发现阶段与训练样本阶段分开：

1. gen_newclid 负责发现严格可证的中间关系 `B`、DDAR 新事实 `A` 及其依赖；
2. 对每个有效 `A`，使用受限的 base_newclid 单独求解；
3. base_newclid 的输入包含题干和目标 `A`，但不泄露对应 `B`；
4. 保存 base_newclid 的失败或未完成反馈；
5. 训练样本输入为“题干 + A + base 反馈”，监督输出为必要的 `B` 或结构化下一步计划；
6. 若 base_newclid 无需 `B` 就能证明 `A`，该样本不属于目标失败数据，应过滤或单独分类；
7. 多轮样本必须携带轮次和祖先依赖，支持训练长程 subgoal 规划。

base_newclid 的基准调用入口继续使用 `newclid_pr_clean2/script/run_interactive_dsl_txt.py`，其运行环境、规则和配置应随样本元数据一并保存。

## 11. 输出与可追溯性

所有数据生成、调试、测试和 base 对照过程产生的中间结果统一保存到：

```text
D:\python_project\DSL\Gen_Newclid
```

不得再将本项目的中间结果写入 `feedback_newclid/rcompute`、源码目录或输入数据目录。输出根目录应作为命令行可显式传入的 `--output-root`，其默认值固定为上述路径；所有子路径都必须先解析并检查仍位于该根目录内。

建议按题目和阶段组织：

```text
Gen_Newclid/
├── runs/<run_id>/
│   ├── manifest.json
│   ├── inputs/
│   │   ├── construction.dsl
│   │   ├── visual_hints.raw.json
│   │   └── visual_hints.normalized.json
│   ├── initial_state/
│   ├── rounds/round_000/
│   │   ├── candidate_cache.json
│   │   ├── probe_results.jsonl
│   │   ├── accepted_b.json
│   │   ├── derived_a.json
│   │   └── state_fingerprint.json
│   ├── base_feedback/
│   ├── samples/
│   └── logs/
└── tests/<test_run_id>/
```

每道题至少保存：

- 原始 construction-only DSL；
- 原始 YOLO JSON、规范化点坐标和规范化可见线段；
- solver 配置、规则版本和随机种子；
- 初始候选 cache；
- 每轮候选的 `duplicate/proved/unproved/invalid` 状态；
- 每个候选的目标表达式、原始方程 fingerprints 和证明方程；
- 每轮回灌的 `B`、新增的 `A` 及 dependency chain；
- gen_newclid 与 base_newclid 的反馈；
- 各阶段耗时、预算终止原因和异常信息。

不得只在终端输出关键证明信息；即使运行失败，也要在对应 run 目录写入 manifest、已完成阶段和结构化错误记录。

## 12. 实施顺序

### 阶段一：建立基线与状态审计

- 固定一组 construction-only DSL、YOLO 点坐标/可见线段 JSON 和单目标回归用例；
- 复用并测试 `run_interactive_dsl_txt.py` 的 VisualHints 解析契约；
- 标出 candidate closure 中所有主状态写入点；
- 实现状态 fingerprint 和结果序列化；
- 确认空目标 DDAR 能稳定运行到 fixpoint。

### 阶段二：实现只读候选查询

- 建立 CandidateWorkspace 和 `persist=False/equation_sink` 接口；
- 将 length、angle3、ratio 的目标局部方程写入局部系统；
- 禁止验证路径向主图和主持久代数系统写入；
- 用完整重建 oracle 做差分测试，确保查询结果与 base 单目标逻辑一致。

### 阶段三：实现三类候选与重复判定

- 接入 `cong`、`angle3_eq`、`eqratio` cache 枚举；
- 实现三类规范目标表达式；
- 在消元前冻结 `original_records`；
- 实现允许符号反号和常数倍的严格重复检查；
- 确认 `eqratio` 支持直接比例关系查询。

### 阶段四：实现轮次调度和回灌

- 冻结 `S_i` 独立验证全部候选；
- 实现候选状态机和批量提交；
- 回灌基础 `B` 并派生合法的 `midp/angle_bisector/perp`；
- DDAR 到 fixpoint，收集依赖新 `B` 的 `A`；
- 实现多轮历史、终止条件和预算。

### 阶段五：组装数据与 base 失败反馈

- 为每个 `A` 调用 base_newclid；
- 过滤 base 可直接解决、依赖不清或数值退化的样本；
- 输出“题干 + A + 反馈 → B”及多轮依赖；
- 将全部中间记录写入 `D:\python_project\DSL\Gen_Newclid` 下对应的 run 目录。

## 13. 必须覆盖的测试

- VisualHints 输入：YOLO JSON 中点坐标和可见线段均被正确解析、规范化并传入 builder；
- 输入校验：缺失点、额外点、非法坐标和退化线段均产生结构化记录；
- 空 goal：DDAR 到 fixpoint，不因 `goals=[]` 提前成功退出；
- 重复 cong：目标表达式已是原始方程，必须删除但不回灌；
- 消元 cong：目标不在原始方程中，可由等量替换推出，必须接受；
- 重复与消元 angle3_eq；
- eqratio 直接关系查询：无需两个比例分别为常量；
- residual 线性化只发生在 CandidateWorkspace，不污染主系统；
- 候选失败、重复和成功后，`S_i` 指纹均保持不变；
- 更换候选枚举顺序，本轮 `B` 集合保持一致；
- 本轮多个 `B` 仅在轮末批量回灌；
- `cong + topology → midp`、`angle3_eq + topology → angle_bisector`、`angle=90° → perp` 均保留完整依赖；
- 多轮链 `B1 → A1 → B2 → A2` 可重放；
- gen 候选单目标查询与 base_newclid 在相同方程选择下结果一致；
- 超时、候选预算和异常不会留下半提交状态。
- 所有中间产物均位于 `D:\python_project\DSL\Gen_Newclid`，不存在越界输出。

## 14. 完成判据

只有同时满足以下条件，第一版 gen_newclid 才算完成：

1. construction-only 输入可稳定建立无目标 DDAR fixpoint；
2. 三类候选均能独立完成重复判定和严格证明；
3. 候选验证对冻结 `S_i` 零污染，且枚举顺序不影响一轮结果；
4. 批量回灌能生成带正确 dependency 的新 `A`；
5. 多轮状态和 `B → A` 长程依赖能够重放；
6. 与 base_newclid 的单目标能力差分测试通过；
7. 可稳定生成包含 base 失败反馈的结构化训练样本；
8. 全部关键中间结果和失败原因可追溯。
