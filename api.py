from __future__ import annotations
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional, List, Tuple
from typing_extensions import Self
from fractions import Fraction


from newclid.agent.ddarn import DDARN
from newclid.formulations.definition import DefinitionJGEX
from newclid.ddar_build_input import build_ddar_input
from newclid.dependencies.dependency_graph import DependencyGraph
from newclid.load_geogebra import load_geogebra
from newclid.numerical.draw_figure import draw_figure
from newclid.algebraic_reasoning.algebraic_manipulator import (
    AlgebraicManipulator,
)
from newclid.formulations.rule import Rule
from newclid.proof import ProofState
from newclid.configs import default_defs_path, default_rules_path
from newclid.agent.agents_interface import DeductiveAgent
from newclid.formulations.problem import ProblemJGEX
from newclid.proof_writing import write_proof_steps
import numpy as np

from newclid.statement import Statement
from newclid.tools import atomize
from newclid.webapp import pull_to_server
from newclid.numerical.geometries import PointNum
from newclid.dependencies.symbols import Point
from newclid.dependencies.dependency import Dependency
try:
    from newclid.DDAR.build import DDAR
except ImportError:
    DDAR = None
from newclid.numeric_solver import NumericGoalSolver
from newclid.metric.problem_coordinate_builder import MetricBuilderConfig
from newclid.problem_precompiler import PrecompileReport, precompile_problem

import time


def _runner_phase_event(event: str, **fields: Any) -> None:
    path = os.getenv("GENESISGEO_RUNNER_PHASE_LOG")
    if not path:
        return
    try:
        payload = {
            "event": event,
            "perf_time": time.perf_counter(),
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        payload.update({k: str(v) if isinstance(v, Path) else v for k, v in fields.items()})
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        return


# Worker function for subprocess isolation (must be at module level for pickling)
def _run_ddar_in_subprocess(
    problem_name, points, premises, goals, max_level, result_queue
):
    """Worker function to run DDAR in a subprocess to isolate memory leaks.

    This function runs in a separate process and puts the result in a queue.
    """
    try:
        solved, dep_graph = DDAR.run_ddar(
            problem_name, points, premises, goals, max_level, {}
        )
        result_queue.put({"success": True, "solved": solved, "dep_graph": dep_graph})
    except Exception as e:
        import traceback

        result_queue.put(
            {"success": False, "error": str(e), "traceback": traceback.format_exc()}
        )


class GeometricSolver:
    def __init__(
        self, proof: "ProofState", rules: list[Rule], deductive_agent: DeductiveAgent
    ) -> None:
        self.proof = proof
        self.rules = rules
        self.goals = proof.goals
        self.rng = proof.rng
        self.deductive_agent = deductive_agent
        self.run_infos: dict[str, Any] = {}

    def run(self, timeout: int = 3600) -> bool:
        infos = self.deductive_agent.run(
            proof=self.proof, rules=self.rules, timeout=timeout
        )
        self.run_infos = infos
        return infos["success"]

        # infos = run_loop(self.deductive_agent, proof=self.proof, rules=self.rules, timeout=timeout)
        # self.run_infos = infos
        # return infos["success"]

    def write_proof_steps(self, out_file: Optional[Path]):
        write_proof_steps(self.proof, out_file)

    def draw_figure(self, *, out_file: Optional[Path]):
        draw_figure(
            self.proof,
            save_to=out_file,
            rng=self.rng,
            figure_kind="proof",
        )

    def draw_problem_figure(self, *, out_file: Optional[Path]):
        draw_figure(
            self.proof,
            save_to=out_file,
            rng=self.rng,
            figure_kind="problem",
        )

    def write_run_infos(self, out_file: Optional[Path]):
        if out_file is None:
            print(self.run_infos)
        else:
            with open(out_file, "w", encoding="utf-8") as f:
                print(self.run_infos, file=f)

    def write_all_outputs(self, out_folder_path: Optional[Path] = None):
        out_folder_path = out_folder_path or self.proof.problem_path
        assert out_folder_path
        out_folder_path.mkdir(exist_ok=True, parents=True)
        self.write_run_infos(out_folder_path / "run_infos.txt")
        self.write_proof_steps(out_folder_path / "proof_steps.txt")
        self.draw_problem_figure(out_file=out_folder_path / "problem_figure.svg")
        self.draw_figure(out_file=out_folder_path / "proof_figure.svg")
        pull_to_server(self.proof, server_path=out_folder_path / "html")
        logging.info("Written all outputs at %s", out_folder_path)


class GeometricSolverBuilder:
    def __init__(self, seed: int = None) -> None:
        self.problemJGEX: Optional[ProblemJGEX] = None
        self._defs: Optional[dict[str, DefinitionJGEX]] = None
        self._rules: Optional[list[Rule]] = None
        self.goals: list[Statement] = []
        self.dep_graph = DependencyGraph(AlgebraicManipulator())
        self.deductive_agent: Optional[DeductiveAgent] = None
        self.seed = seed or 998244353
        self.problem_path: Optional[Path] = None
        self.metric_builder_config = MetricBuilderConfig()
        self.precompile_problem_enabled = False
        self.last_compiled_problem: Optional[ProblemJGEX] = None
        self.last_precompile_report: Optional[PrecompileReport] = None
        self.use_visual_segments: bool = True
        self.visible_segments: list[tuple[str, str]] = []
        self.visual_point_coords: dict[str, tuple[float, float]] = {}
        self.allow_metric_candidate_acceleration = False
        self.trusted_coordinate_topology = False

    @property
    def defs(self) -> dict[str, DefinitionJGEX]:
        if self._defs is None:
            self._defs = DefinitionJGEX.to_dict(
                DefinitionJGEX.parse_txt_file(default_defs_path())
            )
        return self._defs

    @property
    def rules(self) -> list[Rule]:
        if self._rules is None:
            self._rules = Rule.parse_txt_file(default_rules_path())
        return self._rules

    def build(self, max_attempts: int = 10000) -> "GeometricSolver":
        build_started = time.perf_counter()
        _runner_phase_event(
            "api_build_start",
            has_problem=bool(self.problemJGEX),
            precompile_problem_enabled=self.precompile_problem_enabled,
            max_attempts=max_attempts,
        )
        problemJGEX = self.problemJGEX
        if problemJGEX and self.precompile_problem_enabled:
            precompile_started = time.perf_counter()
            _runner_phase_event(
                "api_precompile_start",
                assumption_count=len(problemJGEX.assumptions),
                construction_count=len(problemJGEX.constructions),
                goal_count=len(problemJGEX.goals),
            )
            problemJGEX, report = precompile_problem(
                problemJGEX,
                visible_segments=getattr(self, "visible_segments", None),
                visual_point_coords=getattr(self, "visual_point_coords", None),
            )
            _runner_phase_event(
                "api_precompile_end",
                elapsed_time=time.perf_counter() - precompile_started,
                compiled_assumption_count=len(problemJGEX.assumptions),
                skeleton_ncoll_lowering_count=len(report.skeleton_ncoll_lowerings),
                metric_predicate_lowering_count=len(report.metric_predicate_lowerings),
            )
            self.last_compiled_problem = problemJGEX
            self.last_precompile_report = report
        else:
            self.last_compiled_problem = problemJGEX
            self.last_precompile_report = None
        if self.problemJGEX:
            logging.debug(
                f"Use problemJGEX {problemJGEX} to build the proof state"
            )
            proof_started = time.perf_counter()
            _runner_phase_event("api_proof_state_build_start")
            proof_state = ProofState.build_problemJGEX(
                problemJGEX=problemJGEX,
                defsJGEX=self.defs,
                problem_path=self.problem_path,
                rng=np.random.default_rng(self.seed),
                max_attempts=max_attempts,
                metric_builder_config=self.metric_builder_config,
                use_visual_segments=self.use_visual_segments,
                visible_segments=self.visible_segments,
                allow_metric_candidate_acceleration=(
                    self.allow_metric_candidate_acceleration
                ),
                trusted_coordinate_topology=self.trusted_coordinate_topology,
            )
            _runner_phase_event(
                "api_proof_state_build_end",
                elapsed_time=time.perf_counter() - proof_started,
                dep_graph_size=len(proof_state.dep_graph.hyper_graph),
            )
        else:
            logging.info("Use dep_graph to build the proof state")
            proof_state = ProofState(
                rng=np.random.default_rng(self.seed),
                dep_graph=self.dep_graph,
                problem_path=self.problem_path,
                goals=self.goals,
                defs=self.defs,
            )
            proof_state.dep_graph.use_visual_segments = self.use_visual_segments
            proof_state.dep_graph.add_visible_segments(self.visible_segments)
        if self.deductive_agent is None:
            self.deductive_agent = DDARN()

        if hasattr(self.deductive_agent, "problemJGEX"):
            self.deductive_agent.problemJGEX = problemJGEX

        # proof_state.dep_graph.obtain_numerical_checked_eqangle_and_eqratio()
        _runner_phase_event(
            "api_build_end",
            elapsed_time=time.perf_counter() - build_started,
            dep_graph_size=len(proof_state.dep_graph.hyper_graph),
        )
        return GeometricSolver(proof_state, self.rules, self.deductive_agent)

    def load_problem_from_file(
        self, problems_path: Path, problem_name: str, rename: bool = False
    ) -> Self:
        """
        `translate = True` for better LLM training
        """
        self.problemJGEX = ProblemJGEX.from_file(problems_path, problem_name)
        if rename:
            self.problemJGEX = self.problemJGEX.renamed()
        return self

    def load_problem(self, problem: ProblemJGEX) -> Self:
        self.problemJGEX = problem
        return self

    def with_visual_segments(
        self,
        *,
        enabled: bool = True,
        segments: Optional[list[tuple[str, str]]] = None,
        point_coords: Optional[dict[str, tuple[float, float]]] = None,
    ) -> Self:
        self.use_visual_segments = enabled
        self.dep_graph.use_visual_segments = enabled
        self.visible_segments = list(segments or [])
        self.visual_point_coords = dict(point_coords or {})
        self.dep_graph.visible_segments.clear()
        self.dep_graph.add_visible_segments(self.visible_segments)
        return self

    def with_problem_precompiler(self, *, enabled: bool = True) -> Self:
        self.precompile_problem_enabled = enabled
        return self

    def with_metric_candidate_validation(self, *, enabled: bool = True) -> Self:
        """Allow trusted metric validation for construction-only builds."""

        self.allow_metric_candidate_acceleration = enabled
        return self

    def with_trusted_coordinate_topology(self, *, enabled: bool = True) -> Self:
        """Allow audited input coordinates for topology predicates only."""

        self.trusted_coordinate_topology = enabled
        return self

    def del_goals(self) -> Self:
        if self.problemJGEX:
            self.problemJGEX = ProblemJGEX(
                self.problemJGEX.name,
                self.problemJGEX.constructions,
                self.problemJGEX.assumptions,
                (),
            )
        self.goals = []
        return self

    def load_problem_from_txt(self, problem_txt: str) -> Self:
        self.problemJGEX = ProblemJGEX.from_text(problem_txt)
        return self

    def load_rules_from_txt(self, rule_txt: str) -> Self:
        self._rules = Rule.parse_text(rule_txt)
        return self

    def load_rules_from_file(self, rules_path: Optional[Path] = None) -> Self:
        if rules_path is None:
            rules_path = default_rules_path()
        self._rules = Rule.parse_txt_file(rules_path)
        return self

    def load_defs_from_file(self, defs_path: Optional[Path] = None) -> Self:
        if defs_path is None:
            defs_path = default_defs_path()
        self._defs = DefinitionJGEX.to_dict(DefinitionJGEX.parse_txt_file(defs_path))
        return self

    def load_defs_from_txt(self, defs_txt: str) -> Self:
        self._defs = DefinitionJGEX.to_dict(DefinitionJGEX.parse_text(defs_txt))
        return self

    def with_deductive_agent(self, deductive_agent: DeductiveAgent) -> Self:
        self.deductive_agent = deductive_agent
        return self

    def load_geogebra(self, path: Path) -> Self:
        load_geogebra(path, self.dep_graph)
        return self

    def load_goal(self, goal: str) -> Self:
        goal_statement = Statement.from_tokens(atomize(goal), self.dep_graph)
        assert goal_statement, "goal must parse"
        self.goals.append(goal_statement)
        return self

    def load_goals_file(self, path: Path) -> Self:
        for goal in atomize(path.read_text(), "\n"):
            if goal:
                self.load_goal(goal)
        return self

    def with_problem_path(self, path: Path) -> Self:
        self.problem_path = path
        return self

    def with_metric_coordinate_solver(
        self,
        *,
        enabled: bool,
        debug: bool = False,
        max_attempts: int = 3,
        prior_json: str | None = None,
        delay_numeric_constants: bool = False,
        soft_build: bool = False,
        joint_optimize_all_constraints: bool = False,
        use_prior_as_init_only: bool = False,
        crowd_weight: float = 1e-2,
        crowd_min_separation: float | None = None,
        structural_weight: float = 1.0,
        metric_weight: float = 1.0,
        angle_weight: float = 1.0,
        success_total_loss_tol: float = 5e-2,
        trig_lowering: bool = False,
        continuation_build: bool = False,
        continuation_metric_scale: float = 0.35,
        continuation_angle_scale: float = 0.1,
        carrier_parameterization: bool = False,
        segment_min_length: float | None = None,
        segment_regularizer_weight: float = 2e-2,
        gauge_weight: float = 5.0,
    ) -> Self:
        self.metric_builder_config = MetricBuilderConfig(
            enabled=enabled,
            debug=debug,
            max_attempts=max_attempts,
            prior_json=prior_json,
            delay_numeric_constants=delay_numeric_constants,
            soft_build=soft_build,
            joint_optimize_all_constraints=joint_optimize_all_constraints,
            use_prior_as_init_only=use_prior_as_init_only,
            crowd_weight=crowd_weight,
            crowd_min_separation=crowd_min_separation,
            structural_weight=structural_weight,
            metric_weight=metric_weight,
            angle_weight=angle_weight,
            success_total_loss_tol=success_total_loss_tol,
            trig_lowering=trig_lowering,
            continuation_build=continuation_build,
            continuation_metric_scale=continuation_metric_scale,
            continuation_angle_scale=continuation_angle_scale,
            carrier_parameterization=carrier_parameterization,
            segment_min_length=segment_min_length,
            segment_regularizer_weight=segment_regularizer_weight,
            gauge_weight=gauge_weight,
        )
        return self


class CSolver:
    def __init__(
        self,
        problem: str = "",
        problem_name: str = "anonymity",
        seed: int = 123,
        solver: GeometricSolver = None,
        config_path: Path = None,
        points: List[Tuple[str, Any, Any]] = None,
        premises: List[Tuple[str, List[str]]] = None,
        goals: List[Tuple[str, List[str]]] = None,
        **overrides
    ):
        """
        Initialize CSolver with configuration.

        Args:
            problem: Problem string
            problem_name: Name of the problem
            seed: Random seed
            solver: Optional pre-built GeometricSolver
            config_path: Path to config file (default: None, uses default config)
            points: Pre-built points list (lowest priority, used only when no other init path applies)
            premises: Pre-built premises list (used together with points/goals)
            goals: Pre-built goals list (used together with points/premises)
            **overrides: Config overrides (e.g., using_log=True, using_exp=False, light=True)

        Examples:
            # Use default config
            CSolver(fl_statement, solver=solver)

            # Use custom config file
            CSolver(fl_statement, solver=solver, config_path=Path("my_config.json"))

            # Override config
            CSolver(fl_statement, solver=solver, using_log=True)

            # Custom config + override
            CSolver(fl_statement, solver=solver, config_path=Path("my_config.json"), using_log=True)

            # Directly supply pre-built data (lowest priority)
            CSolver(points=pts, premises=prems, goals=gls)
        """
        from newclid.configs import load_solver_config

        # Load config with overrides
        final_config = load_solver_config(config_path, **overrides)

        self.problem = problem
        self.problem_name = problem_name
        self.seed = seed
        self.config = final_config

        self.points: List[Tuple[str, Any, Any]] = []
        self.premises: List[Tuple[str, List[str]]] = []
        self.goals: List[Tuple[str, List[str]]] = []
        self.useful_points: List[str] = []

        if final_config.get('light', False):
            # 轻量化路径：跳过 dep_graph、Matcher、rely 等符号推理开销
            self.solver = None
            problemJGEX = ProblemJGEX.from_text(self.problem)
            _defs = DefinitionJGEX.to_dict(
                DefinitionJGEX.parse_txt_file(default_defs_path())
            )
            rng = np.random.default_rng(self.seed)
            self.points, self.premises, self.goals = build_ddar_input(
                problemJGEX, _defs, rng
            )
            for _, args in self.premises:
                for a in args:
                    if a and a not in self.useful_points:
                        self.useful_points.append(a)
        elif solver is None and problem:
            self.solver = (
                GeometricSolverBuilder(self.seed)
                .load_problem_from_txt(self.problem)
                .build()
            )
            self._extract_premises()
            self._extract_goals()
            self._extract_points()
        elif solver is not None:
            self.solver = solver
            self._extract_premises()
            self._extract_goals()
            self._extract_points()
        elif points is not None and premises is not None and goals is not None:
            # 直接传入预构建数据，跳过所有解析和推理初始化
            self.solver = None
            self.points = list(points) if points is not None else []
            self.premises = list(premises) if premises is not None else []
            self.goals = list(goals) if goals is not None else []
            for _, args in self.premises:
                for a in args:
                    if a and a not in self.useful_points:
                        self.useful_points.append(a)

    # -------------------- 内部方法 -------------------- #
    def _extract_points(self):
        """提取几何点"""
        for name, point in self.solver.proof.symbols_graph.name2node.items():
            if isinstance(point.num, PointNum) and name in self.useful_points:
                self.points.append((name, point.num.x, point.num.y))

    def _extract_premises(self):
        """提取前提"""
        for stmt in self.solver.proof.dep_graph.hyper_graph:
            predicate = stmt.predicate.NAME
            args = []
            for pt in stmt.args:
                if isinstance(pt, Fraction):
                    args.append(str(pt))
                else:
                    args.append(pt.name)
                    if pt.name not in self.useful_points:
                        self.useful_points.append(pt.name)
            self.premises.append((predicate, args))

    def _extract_goals(self):
        """提取目标"""
        for stmt in self.solver.proof.goals:
            predicate = stmt.predicate.NAME
            args = []
            for pt in stmt.args:
                if isinstance(pt, Fraction):
                    args.append(str(pt))
                else:
                    args.append(pt.name)
                    if pt.name not in self.useful_points:
                        self.useful_points.append(pt.name)
            self.goals.append((predicate, args))

    # -------------------- 核心方法 -------------------- #
    @staticmethod
    def _ddar_supported_predicates() -> set[str]:
        return {
            "aconst",
            "circle",
            "coll",
            "ncoll",
            "cong",
            "contri",
            "contrir",
            "cyclic",
            "eqangle",
            "eqratio",
            "midp",
            "orthocenter",
            "para",
            "perp",
            "rconst",
            "simtri",
            "simtrir",
            "thales",
            "eqpoint",
            "constline",
            "secant",
            "tangent",
            "npara",
            "sameside",
            "nsameside",
            "sameclock",
            "PythagoreanPremises",
            "PythagoreanConclusions",
        }

    def _build_proof_state_from_raw_dep_graph(self, dep_graph_rows):
        point_names = [name for name, _, _ in self.points]
        problem_text = ""
        if point_names:
            constructions = "; ".join(f"{n} = free {n}" for n in point_names)
            problem_text = constructions
        problemJGEX = ProblemJGEX.from_text(problem_text)
        proof = ProofState.build_problemJGEX(
            problemJGEX=problemJGEX,
            defsJGEX=DefinitionJGEX.to_dict(DefinitionJGEX.parse_txt_file(default_defs_path())),
            problem_path=None,
            max_attempts=1,
            rng=np.random.default_rng(self.seed),
        )
        dep_graph = proof.dep_graph
        for name, x, y in self.points:
            pt = dep_graph.symbols_graph.name2node[name]
            assert isinstance(pt, Point)
            pt.num = PointNum(x, y)

        for predicate, args in self.premises:
            stmt = Statement.from_tokens(tuple([predicate] + list(args)), dep_graph)
            if stmt is None:
                continue
            dep = Dependency.mk(stmt, "Premise", ())
            dep.add()

        for stmt_tokens, deps_tokens, reason in dep_graph_rows:
            conclusion = Statement.from_tokens(tuple(stmt_tokens), dep_graph)
            if conclusion is None:
                continue
            why = []
            ok = True
            for dep_tokens in deps_tokens:
                prem = Statement.from_tokens(tuple(dep_tokens), dep_graph)
                if prem is None or prem == conclusion:
                    ok = False
                    break
                why.append(prem)
            if not ok:
                continue
            dep = Dependency.mk(conclusion, reason, tuple(why))
            if conclusion not in dep_graph.hyper_graph:
                dep.add()

        goals_stmts: list[Statement] = []
        for predicate, args in self.goals:
            goal_stmt = Statement.from_tokens(tuple([predicate] + list(args)), dep_graph)
            if goal_stmt is not None:
                goals_stmts.append(goal_stmt)

        proof.goals = goals_stmts
        return proof

    def run(
        self,
        max_level: int = 500,
        save_path: str | Path | None = None,
        custom_rules: List[str] = None,
    ) -> bool:
        """
        运行 DDAR 并执行求解。
        :param max_level: 最大推理层数
        :param save_path: 可选，保存证明步骤的路径。
        :return: bool 表示是否成功求解。
        """
        t0 = time.time()

        premises_for_ddar = self.premises
        goals_for_ddar = self.goals
        if self.config.get("enable_numeric_solver", False):
            supported = self._ddar_supported_predicates()
            premises_for_ddar = [p for p in self.premises if p[0] in supported]
            goals_for_ddar = [g for g in self.goals if g[0] in supported]

        if custom_rules:
            solved, dep_graph = DDAR.run_ddar_with_custom_theorems(
                self.problem_name,
                self.points,
                premises_for_ddar,
                goals_for_ddar,
                custom_rules,
                max_level,
                self.config,
            )
        else:
            solved, dep_graph = DDAR.run_ddar(
                self.problem_name,
                self.points,
                premises_for_ddar,
                goals_for_ddar,
                max_level,
                self.config,
            )

        if self.solver is not None:
            materialize_ddar_results = self.config.get("materialize_ddar_results", True)
            for stmt, deps, reason in dep_graph:
                conclusion = Statement.from_tokens(stmt, self.solver.proof.dep_graph)
                if conclusion is None:
                    continue
                why = []
                flag = True
                for dep in deps:
                    premise = Statement.from_tokens(dep, self.solver.proof.dep_graph)
                    if premise is None or premise == conclusion:
                        flag = False
                        break
                    why.append(premise)
                if not flag:
                    continue
                dep = Dependency.mk(conclusion, reason, tuple(why))
                if conclusion not in self.solver.proof.dep_graph.hyper_graph:
                    if materialize_ddar_results:
                        dep.add()
                    else:
                        self.solver.proof.dep_graph.hyper_graph[conclusion] = dep

            self.solver.run_infos["success"] = solved
            self.solver.run_infos["runtime"] = time.time() - t0

            if self.config.get("enable_numeric_solver", False):
                numeric_solver = NumericGoalSolver(
                    proof_state=self.solver.proof,
                    problem=self.problem,
                    goals=self.solver.proof.goals,
                    config=self.config,
                )
                numeric_results = numeric_solver.solve_all_compute_goals()
                self.solver.run_infos["numeric_results"] = [
                    r.debug for r in numeric_results
                ]
                solved = self.solver.proof.check_goals()
                self.solver.run_infos["success"] = solved
        elif self.config.get("enable_numeric_solver", False):
            temp_proof = self._build_proof_state_from_raw_dep_graph(dep_graph)
            numeric_solver = NumericGoalSolver(
                proof_state=temp_proof,
                problem=self.problem,
                goals=temp_proof.goals,
                config=self.config,
            )
            numeric_results = numeric_solver.solve_all_compute_goals()
            solved = temp_proof.check_goals()
            self.numeric_run_infos = {
                "success": solved,
                "runtime": time.time() - t0,
                "numeric_results": [r.debug for r in numeric_results],
            }

        # print(self.solver.proof.check_goals())

        if solved:
            # print(
            # f"[CSolver] Problem {self.problem_name} solved successfully ✅")
            if save_path:
                out_path = Path(save_path)
                self.solver.write_proof_steps(out_path)
                # print(f"[CSolver] Proof steps written to {out_path}")

        return solved

    def possible_goals(self) -> List[str]:
        return DDAR.get_possible_goals(self.problem_name, self.points, self.premises)

    # -------------------- 辅助输出 -------------------- #
    def print_info(self):
        """打印提取的几何点、前提与目标"""
        print("\n[Points]")
        for p in self.points:
            print(p)
        print("\n[Premises]")
        for pr in self.premises:
            print(pr)
        print("\n[Goals]")
        for g in self.goals:
            print(g)
