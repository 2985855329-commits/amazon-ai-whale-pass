"""限界上下文：Multi-Agent 任务调度 / Harness Engineering。

Harness = Instruction + Tool + Environment + State + Feedback 五个子系统，
配合 PlannerService 与 LoopController 控制长链路履约任务、失败降级。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from .intent import INTENT_META, IntentType, RouteDecision
from .knowledge import RetrievedDocument
from .shared import Confidence, clamp, new_id


class AgentRole(str, Enum):
    COORDINATOR = "coordinator"
    WAREHOUSE = "warehouse"
    RISK = "risk"
    SERVICE = "service"
    SETTLEMENT = "settlement"
    INVENTORY = "inventory"


AGENT_META: dict[AgentRole, dict[str, Any]] = {
    AgentRole.COORDINATOR: {
        "label": "运营总控 Agent", "short": "总控",
        "desc": "拆解亚马逊运营目标，编排内容、合规、客服与广告资源并汇总结论",
        "tools": ("knowledge_search", "asin_lookup", "review_insight", "risk_score"), "color": "#6366f1",
    },
    AgentRole.WAREHOUSE: {
        "label": "Listing 创作 Agent", "short": "Listing",
        "desc": "标题、五点、A+ 结构化创作与关键词埋词布局",
        "tools": ("listing_draft", "keyword_research"), "color": "#14b8a6",
    },
    AgentRole.RISK: {
        "label": "合规审核 Agent", "short": "合规",
        "desc": "禁词、夸大宣传、侵权风险研判与人工审批触发",
        "tools": ("compliance_check", "risk_score"), "color": "#f59e0b",
    },
    AgentRole.SERVICE: {
        "label": "买家售后 Agent", "short": "售后",
        "desc": "买家消息回复、退换货、差评洞察与满意度闭环",
        "tools": ("review_insight", "knowledge_search"), "color": "#ec4899",
    },
    AgentRole.SETTLEMENT: {
        "label": "广告分析 Agent", "short": "广告",
        "desc": "ACoS 诊断、竞价调整、否定关键词与预算分析",
        "tools": ("ad_optimize", "keyword_research"), "color": "#8b5cf6",
    },
    AgentRole.INVENTORY: {
        "label": "库存履约 Agent", "short": "库存履约",
        "desc": "订单状态追踪、异常件处置、FBA 库存健康与补货建议",
        "tools": ("order_lookup", "fba_inventory", "replenishment_advice"),
        "color": "#22c55e",
    },
}

HARNESS_SUBSYSTEMS = (
    {"key": "instruction", "label": "指令子系统", "desc": "角色提示词、约束与输出契约"},
    {"key": "tool", "label": "工具子系统", "desc": "Function Calling 工具注册与调用审计"},
    {"key": "environment", "label": "环境子系统", "desc": "集合白名单、循环上限与超时护栏"},
    {"key": "state", "label": "状态子系统", "desc": "任务状态机、检查点与断点续跑"},
    {"key": "feedback", "label": "反馈子系统", "desc": "Reflection、补充检索与降级判定"},
)


class TaskStatus(str, Enum):
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass(frozen=True)
class PlanStep:
    index: int
    role: AgentRole
    action: str
    tool: str
    reason: str

    def as_dict(self) -> dict:
        return {"index": self.index, "role": self.role.value, "action": self.action,
                "tool": self.tool, "reason": self.reason}


@dataclass(frozen=True)
class AgentStep:
    index: int
    loop: int
    role: str
    phase: str  # PLAN | ROUTE | ACT | OBSERVE | REFLECT | SYNTHESIZE
    title: str
    detail: str
    status: str  # ok | degraded | skipped
    duration_ms: float
    tool: str = ""
    confidence: float = 0.0

    def as_dict(self) -> dict:
        return {"index": self.index, "loop": self.loop, "role": self.role,
                "phase": self.phase, "title": self.title, "detail": self.detail,
                "status": self.status, "duration_ms": round(self.duration_ms, 2),
                "tool": self.tool, "confidence": round(self.confidence, 3)}


@dataclass
class AgentTask:
    """Agent 任务聚合根。"""
    task_id: str
    session_id: str
    query: str
    intents: list[str] = field(default_factory=list)
    plan: list[PlanStep] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    loops: int = 0
    status: TaskStatus = TaskStatus.PLANNED
    warnings: list[str] = field(default_factory=list)
    confidence: float = 0.0

    def append_step(self, **kwargs: Any) -> AgentStep:
        step = AgentStep(index=len(self.steps) + 1, **kwargs)
        self.steps.append(step)
        return step

    def as_dict(self) -> dict:
        return {"task_id": self.task_id, "query": self.query, "intents": self.intents,
                "plan": [p.as_dict() for p in self.plan],
                "steps": [s.as_dict() for s in self.steps],
                "loops": self.loops, "status": self.status.value,
                "warnings": self.warnings, "confidence": round(self.confidence, 3)}


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    payload: dict[str, Any]
    error: str = ""


@runtime_checkable
class ITool(Protocol):
    name: str
    description: str

    def invoke(self, args: dict[str, Any]) -> ToolResult: ...


@dataclass
class HarnessContext:
    query: str
    intents: tuple[IntentType, ...]
    route: RouteDecision
    evidence: list[RetrievedDocument]
    memory: dict[str, Any]
    loop: int = 1

    @property
    def evidence_ids(self) -> list[str]:
        return [e.doc.doc_id for e in self.evidence]


@dataclass
class AgentOutput:
    role: AgentRole
    content: str
    confidence: float
    citations: list[str] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    needs_more_evidence: bool = False
    risk_note: str = ""

    def as_dict(self) -> dict:
        return {"role": self.role.value, "label": AGENT_META[self.role]["label"],
                "content": self.content, "confidence": round(self.confidence, 3),
                "citations": self.citations, "tool_calls": self.tool_calls,
                "needs_more_evidence": self.needs_more_evidence, "risk_note": self.risk_note}


@runtime_checkable
class ISpecialistAgent(Protocol):
    role: AgentRole

    def run(self, ctx: HarnessContext, tools: "ToolSubsystem") -> AgentOutput: ...


class InstructionSubsystem:
    """为每个 Agent 装配系统提示词、硬约束与输出契约。"""

    def build(self, role: AgentRole, route: RouteDecision) -> dict[str, Any]:
        meta = AGENT_META[role]
        labels = "、".join(INTENT_META[i].label for i in route.intents)
        return {
            "role": role.value,
            "system_prompt": (
                f"你是亚马逊 AI 运营平台的{meta['label']}。职责：{meta['desc']}。"
                f"当前任务意图：{labels}。仅依据召回证据与工具返回作答，"
                "不得臆造政策、ACoS、评分与合规结论。"
            ),
            "constraints": [
                "结论必须绑定证据编号或工具返回",
                "涉及政策 / 费率 / 竞价须标注口径与生效日期",
                "高风险操作必须输出人工审批建议",
                f"检索集合限定：{'、'.join(route.collections)}",
            ],
            "output_schema": ["content", "confidence", "citations", "tool_calls", "risk_note"],
        }


class ToolSubsystem:
    """Function Calling 工具注册表 + 调用审计。"""

    def __init__(self) -> None:
        self._registry: dict[str, ITool] = {}
        self.audit: list[dict[str, Any]] = []

    def register(self, tool: ITool) -> None:
        self._registry[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._registry)

    def describe(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description}
                for t in self._registry.values()]

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        tool = self._registry.get(name)
        if tool is None:
            result = ToolResult(False, {}, f"未注册工具: {name}")
        else:
            try:
                result = tool.invoke(args)
            except Exception as exc:  # 工具失败不击穿 Harness，交由反馈子系统降级
                result = ToolResult(False, {}, f"{name} 执行异常: {exc}")
        self.audit.append({"tool": name, "args": args, "ok": result.ok,
                           "error": result.error})
        return result


class EnvironmentSubsystem:
    """约束 Agent 可见环境与资源上限。"""

    def __init__(self, max_loops: int, max_tool_calls: int) -> None:
        self.max_loops = max_loops
        self.max_tool_calls = max_tool_calls

    def snapshot(self, route: RouteDecision) -> dict[str, Any]:
        return {"allowed_collections": list(route.collections),
                "max_loops": self.max_loops, "max_tool_calls_per_step": self.max_tool_calls,
                "sandbox": True, "network": "restricted"}


class StateSubsystem:
    """任务状态机与检查点。"""

    ALLOWED = {
        TaskStatus.PLANNED: {TaskStatus.RUNNING, TaskStatus.FAILED},
        TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.DEGRADED, TaskStatus.FAILED},
        TaskStatus.DEGRADED: {TaskStatus.COMPLETED},
        TaskStatus.COMPLETED: set(),
        TaskStatus.FAILED: set(),
    }

    def __init__(self) -> None:
        self.checkpoints: list[dict[str, Any]] = []

    def transition(self, task: AgentTask, target: TaskStatus) -> None:
        if target not in self.ALLOWED.get(task.status, set()) and target != task.status:
            return
        task.status = target
        self.checkpoint(task)

    def checkpoint(self, task: AgentTask) -> None:
        self.checkpoints.append({"task_id": task.task_id, "status": task.status.value,
                                 "loops": task.loops, "steps": len(task.steps)})


class FeedbackSubsystem:
    """Reflection：判断是否需要 Loop 补充检索，以及是否触发降级。"""

    def reflect(self, outputs: list[AgentOutput], evidence: list[RetrievedDocument],
                min_docs: int, low_confidence: float) -> tuple[bool, str, list[str]]:
        warnings: list[str] = []
        if not outputs:
            return True, "无有效 Agent 输出，触发降级重试", ["所有 Agent 未产出有效结论"]
        weak = [o for o in outputs if o.confidence < low_confidence]
        if weak:
            warnings.append(f"{len(weak)} 个 Agent 置信度偏低，结论按保守口径输出")
        if len(evidence) < min_docs:
            return True, f"仅召回 {len(evidence)} 条证据，低于 {min_docs} 条，触发补充检索", warnings
        if any(o.needs_more_evidence for o in outputs):
            return True, "Agent 显式请求补充证据，进入下一轮 Loop", warnings
        return False, "证据充分，退出 Loop 进入汇总", warnings


class LoopController:
    def __init__(self, max_loops: int) -> None:
        self.max_loops = max_loops

    def can_continue(self, task: AgentTask) -> bool:
        return task.loops < self.max_loops


class PlannerService:
    """任务规划：由路由决策生成有序 Agent 执行计划。"""

    def plan(self, route: RouteDecision) -> list[PlanStep]:
        roles: list[AgentRole] = []
        for name in route.agents:
            try:
                role = AgentRole(name)
            except ValueError:
                continue
            if role not in roles:
                roles.append(role)
        if AgentRole.COORDINATOR not in roles:
            roles.insert(0, AgentRole.COORDINATOR)
        # 协调者领衔，汇总者收口；其余专业 Agent 并行展开
        others = [r for r in roles if r != AgentRole.COORDINATOR]
        ordered = [AgentRole.COORDINATOR, *others]
        tool_of = {
            AgentRole.COORDINATOR: "knowledge_search",
            AgentRole.WAREHOUSE: "listing_draft",
            AgentRole.RISK: "compliance_check",
            AgentRole.SERVICE: "review_insight",
            AgentRole.SETTLEMENT: "ad_optimize",
            AgentRole.INVENTORY: "order_lookup",
        }
        return [
            PlanStep(i + 1, role, AGENT_META[role]["desc"][:22], tool_of[role],
                     f"由 {route.strategy} 路由策略按意图 {route.reason[:18]}… 分发")
            for i, role in enumerate(ordered)
        ]


class Harness:
    """Harness Engineering 门面：编排五子系统 + Loop Engineering 控制流。"""

    def __init__(self, instruction: InstructionSubsystem, tools: ToolSubsystem,
                 environment: EnvironmentSubsystem, state: StateSubsystem,
                 feedback: FeedbackSubsystem, loop: LoopController) -> None:
        self.instruction = instruction
        self.tools = tools
        self.environment = environment
        self.state = state
        self.feedback = feedback
        self.loop = loop

    def run(self, task: AgentTask, route: RouteDecision,
            evidence: list[RetrievedDocument], memory: dict[str, Any],
            agents: dict[AgentRole, ISpecialistAgent]) -> tuple[AgentTask, list[AgentOutput]]:
        self.state.transition(task, TaskStatus.RUNNING)
        task.append_step(loop=0, role="harness", phase="PLAN", title="任务规划",
                         detail=f"生成 {len(task.plan)} 步执行计划，策略 {route.strategy}",
                         status="ok", duration_ms=0.6, confidence=1.0)
        task.append_step(loop=0, role="harness", phase="ROUTE", title="动态路由",
                         detail=f"锁定集合 {'、'.join(route.collections)}", status="ok",
                         duration_ms=0.4, confidence=route.strategy != "clarify" and 1.0 or 0.5)

        all_outputs: list[AgentOutput] = []
        ctx = HarnessContext(task.query, route.intents, route, evidence, memory, loop=1)
        needs_more = True
        reason = "首轮执行"
        while needs_more and self.loop.can_continue(task):
            task.loops += 1
            ctx.loop = task.loops
            round_outputs: list[AgentOutput] = []
            for step in task.plan:
                agent = agents.get(step.role)
                if agent is None:
                    continue
                instruction = self.instruction.build(step.role, route)
                started = time.perf_counter()
                try:
                    output = agent.run(ctx, self.tools)
                    status = "ok"
                    detail = output.content[:90]
                except Exception as exc:
                    output = AgentOutput(step.role, "工具链路异常，本 Agent 已跳过，由协调 Agent 兜底。",
                                         0.2, needs_more_evidence=True)
                    status = "degraded"
                    detail = f"降级：{exc}"
                    task.warnings.append(f"{step.role.value} 执行失败并降级")
                elapsed = (time.perf_counter() - started) * 1000
                task.append_step(loop=task.loops, role=step.role.value, phase="ACT",
                                 title=AGENT_META[step.role]["label"], detail=detail,
                                 status=status, duration_ms=elapsed,
                                 tool=step.tool, confidence=output.confidence)
                task.append_step(loop=task.loops, role=step.role.value, phase="OBSERVE",
                                 title="工具回执",
                                 detail=("调用 " + "、".join(output.tool_calls)) if output.tool_calls else "无工具调用",
                                 status="ok" if output.tool_calls else "skipped",
                                 duration_ms=0.3, confidence=output.confidence)
                round_outputs.append(output)
                ctx.memory["instruction"] = instruction["system_prompt"]

            all_outputs.extend(round_outputs)
            needs_more, reason, warnings = self.feedback.reflect(
                round_outputs, evidence, 2, 0.45
            )
            task.warnings.extend(warnings)
            task.append_step(loop=task.loops, role="harness", phase="REFLECT",
                             title="反馈评估", detail=reason, status="ok",
                             duration_ms=0.5, confidence=0.9)
            if needs_more and not self.loop.can_continue(task):
                task.warnings.append("达到 Loop 上限，强制进入保守汇总")
                break

        if not all_outputs:
            fallback = AgentOutput(
                AgentRole.COORDINATOR,
                "检索与工具链路均不可用，已启用保守降级：建议人工复核 Listing、政策口径与广告数据后再执行操作。",
                0.25,
            )
            all_outputs = [fallback]
            task.status = TaskStatus.FAILED
            task.warnings.append("全链路降级")

        task.confidence = clamp(sum(o.confidence for o in all_outputs) / len(all_outputs))
        degraded = task.status == TaskStatus.FAILED or any(
            s.status == "degraded" for s in task.steps
        )
        self.state.transition(task, TaskStatus.DEGRADED if degraded else TaskStatus.COMPLETED)
        task.append_step(loop=task.loops, role="harness", phase="SYNTHESIZE", title="结论汇总",
                         detail=f"聚合 {len(all_outputs)} 份 Agent 输出，平均置信度 {task.confidence:.2f}",
                         status="ok", duration_ms=0.8, confidence=task.confidence)
        return task, all_outputs
