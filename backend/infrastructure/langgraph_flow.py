"""LangGraph 真实 Agent 编排：PLAN -> ACT(Function Calling) -> OBSERVE -> REFLECT -> APPROVAL -> SYNTHESIZE。

与旧 Harness while 循环的区别：
- 控制流由图定义，节点输入输出统一为可序列化状态；
- 模型通过 tools 协议自主选工具，工具回执以 tool message 回灌模型；
- SqliteSaver 持久化每个检查点，interrupt() 实现人工审批断点；
- 模型调用失败由图级重试 + 适配器指数退避双层兜底。
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..config import Settings
from ..domain.agent import (
    AgentOutput, AgentRole, AgentStep, AgentTask, InstructionSubsystem,
    PlanStep, PlannerService, TaskStatus, ToolSubsystem,
)
from ..domain.intent import IntentType, RouteDecision
from ..domain.memory import ApprovalRecord, IStateRepository, TaskRecord
from ..domain.shared import new_id
from .function_calling import openai_tools, tool_result_messages
from .llm import GenerationRequest

try:
    from .llm_remote import SYSTEM_PROMPT
except ImportError:  # pragma: no cover - 模块始终存在，保留兼容
    SYSTEM_PROMPT = "你是亚马逊运营助手，仅依据证据与工具回执作答。"


class GraphState(TypedDict, total=False):
    task_id: str
    session_id: str
    thread_id: str
    tenant_id: str
    query: str
    intents: list[str]
    route: dict[str, Any]
    evidence: list[dict[str, Any]]
    session_context: str
    plan: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    draft_answer: str
    agent_outputs: list[dict[str, Any]]
    loops: int
    retries: int
    confidence: float
    warnings: list[str]
    status: str
    needs_approval: bool
    approval_id: str
    approval_decision: dict[str, Any]
    final_answer: str
    model: str
    tokens: int
    llm_error: str


@dataclass
class GraphRunResult:
    task: AgentTask
    outputs: list[AgentOutput]
    answer: str
    interrupted: bool = False
    approval_id: str = ""
    approval_subject: str = ""
    warnings: list[str] = field(default_factory=list)
    tokens: int = 0
    model: str = ""
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    thread_id: str = ""


def _route_from_dict(data: dict[str, Any]) -> RouteDecision:
    return RouteDecision(
        strategy=data.get("strategy", "single"),
        intents=tuple(IntentType(i) for i in data.get("intents", [])),
        collections=tuple(data.get("collections", [])),
        agents=tuple(data.get("agents", [])),
        needs_clarification=bool(data.get("needs_clarification", False)),
        reason=data.get("reason", ""),
    )


def _evidence_objects(items: list[dict[str, Any]]) -> list[Any]:
    """重建 LLM prompt 所需的最小证据视图，避免把 dataclass 塞进检查点。"""
    from types import SimpleNamespace

    result = []
    for item in items:
        doc = SimpleNamespace(
            doc_id=item.get("doc_id", ""), title=item.get("title", ""),
            source=item.get("source", ""), updated_at=item.get("updated_at", ""),
            content=item.get("content", ""), tags=item.get("tags", []),
        )
        result.append(SimpleNamespace(
            doc=doc, rrf_score=item.get("rrf_score", 0.0),
            rerank_score=item.get("rerank_score", 0.0),
            channels=tuple(item.get("channels", [])), rank=item.get("rank", 0),
            snippet=item.get("snippet", ""),
        ))
    return result


def _task_from_state(state: GraphState) -> AgentTask:
    task = AgentTask(
        state.get("task_id", ""), state.get("session_id", ""), state.get("query", ""),
        list(state.get("intents", [])),
    )
    task.plan = [
        PlanStep(
            index=int(p.get("index", i + 1)),
            role=AgentRole(p.get("role", AgentRole.COORDINATOR.value)),
            action=str(p.get("action", "")), tool=str(p.get("tool", "")),
            reason=str(p.get("reason", "")),
        )
        for i, p in enumerate(state.get("plan", []))
    ]
    task.steps = [AgentStep(**s) for s in state.get("steps", [])]
    task.loops = int(state.get("loops", 0))
    task.status = TaskStatus(state.get("status", TaskStatus.RUNNING.value))
    task.warnings = list(state.get("warnings", []))
    task.confidence = float(state.get("confidence", 0.0))
    return task


class LangGraphAgentFlow:
    """可恢复、可审批、带工具调用回执的 Agent 图。"""

    def __init__(self, settings: Settings, llm: Any, tools: ToolSubsystem,
                 planner: PlannerService, state_repo: IStateRepository,
                 instruction: InstructionSubsystem | None = None,
                 db_conn: sqlite3.Connection | None = None) -> None:
        self.settings = settings
        self.llm = llm
        self.tools = tools
        self.planner = planner
        self.state_repo = state_repo
        self.instruction = instruction or InstructionSubsystem()
        self.tool_names = tools.names()[: settings.max_tool_calls_per_step]
        self._saver = SqliteSaver(db_conn or sqlite3.connect(
            settings.agent_db_path, check_same_thread=False
        ))
        self.graph = self._build_graph()

    def close(self) -> None:
        connection = getattr(self._saver, "conn", None)
        if connection is not None:
            connection.close()

    def _build_graph(self) -> Any:
        builder = StateGraph(GraphState)
        builder.add_node("plan", self._plan)
        builder.add_node("call_model", self._call_model)
        builder.add_node("execute_tools", self._execute_tools)
        builder.add_node("reflect", self._reflect)
        builder.add_node("human_approval", self._human_approval)
        builder.add_node("synthesize", self._synthesize)

        builder.add_edge(START, "plan")
        builder.add_edge("plan", "call_model")
        builder.add_conditional_edges("call_model", self._after_model, {
            "tools": "execute_tools",
            "reflect": "reflect",
            "retry": "call_model",
            "synthesize": "synthesize",
        })
        builder.add_edge("execute_tools", "call_model")
        builder.add_conditional_edges("reflect", self._after_reflect, {
            "call_model": "call_model",
            "approval": "human_approval",
            "synthesize": "synthesize",
        })
        builder.add_edge("human_approval", "synthesize")
        builder.add_edge("synthesize", END)
        return builder.compile(checkpointer=self._saver)

    def _steps(self, state: GraphState) -> list[dict[str, Any]]:
        return list(state.get("steps", []))

    def _append_step(self, state: GraphState, **kwargs: Any) -> list[dict[str, Any]]:
        steps = self._steps(state)
        step = AgentStep(index=len(steps) + 1, **kwargs)
        steps.append(step.as_dict())
        return steps

    def _plan(self, state: GraphState) -> dict[str, Any]:
        route = _route_from_dict(state.get("route", {}))
        plan = [p.as_dict() for p in self.planner.plan(route)]
        steps = self._steps(state)
        steps.append(AgentStep(
            index=1, loop=0, role="harness", phase="PLAN", title="LangGraph 任务规划",
            detail=f"生成 {len(plan)} 步计划，策略 {route.strategy}", status="ok",
            duration_ms=0.5, confidence=1.0,
        ).as_dict())
        steps.append(AgentStep(
            index=2, loop=0, role="harness", phase="ROUTE", title="动态路由",
            detail="锁定集合 " + "、".join(route.collections), status="ok",
            duration_ms=0.3, confidence=0.9 if route.strategy != "clarify" else 0.5,
        ).as_dict())
        return {
            "plan": plan, "steps": steps, "loops": 1, "retries": 0,
            "status": TaskStatus.RUNNING.value, "warnings": [],
            "tool_results": [], "pending_tool_calls": [], "agent_outputs": [],
            "draft_answer": "", "tokens": 0, "llm_error": "",
            "needs_approval": False, "approval_id": "", "final_answer": "",
        }

    def _call_model(self, state: GraphState) -> dict[str, Any]:
        loops = int(state.get("loops", 1)) + 1
        updated: dict[str, Any] = {"loops": loops}
        if loops > self.settings.max_graph_steps:
            updated["warnings"] = list(state.get("warnings", [])) + ["达到图执行步数上限，进入保守汇总"]
            updated["draft_answer"] = state.get("draft_answer") or (
                "本轮工具链路未产出足量结论，按保守口径建议人工复核后再执行运营动作。"
            )
            updated["pending_tool_calls"] = []
            return updated

        route = _route_from_dict(state.get("route", {}))
        req = GenerationRequest(
            query=state.get("query", ""),
            intents=route.intents,
            evidence=_evidence_objects(state.get("evidence", [])),
            strategy=route.strategy,
            session_context=state.get("session_context", ""),
        )
        tools = openai_tools(self.tool_names)
        messages = list(state.get("messages", []))
        if not messages:
            evidence_text = "\n".join(
                f"[{i + 1}] {e.get('title', '')}: {e.get('content', '')[:320]}"
                for i, e in enumerate(state.get("evidence", [])[:6])
            ) or "（无召回证据）"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"用户问题：{state.get('query', '')}\n"
                    f"意图：{'、'.join(state.get('intents', []))}\n"
                    f"历史上下文：{state.get('session_context') or '无'}\n"
                    f"检索证据：\n{evidence_text}"
                )},
            ]

        try:
            gen = self.llm.generate(req, tools=tools, tool_choice="auto", messages=messages)
        except Exception as exc:
            retries = int(state.get("retries", 0)) + 1
            updated["retries"] = retries
            updated["llm_error"] = str(exc)
            updated["warnings"] = list(state.get("warnings", [])) + [f"LLM 调用失败：{exc}"]
            if retries <= 1:
                updated["pending_tool_calls"] = []
                updated["draft_answer"] = ""
                return updated
            updated["draft_answer"] = (
                "大模型服务暂时不可用，已启用证据约束降级结论；请核对检索证据后人工复核。"
            )
            updated["pending_tool_calls"] = []
            return updated

        updated["llm_error"] = ""
        updated["model"] = gen.model
        updated["tokens"] = int(state.get("tokens", 0)) + gen.total_tokens
        if gen.tool_calls:
            updated["pending_tool_calls"] = gen.tool_calls
            updated["draft_answer"] = ""
            messages.append({
                "role": "assistant", "content": gen.answer or "",
                "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c.get("arguments", {}), ensure_ascii=False),
                    }}
                    for c in gen.tool_calls
                ],
            })
        else:
            updated["pending_tool_calls"] = []
            updated["draft_answer"] = gen.answer
            messages.append({"role": "assistant", "content": gen.answer})
        updated["messages"] = messages
        return updated

    def _after_model(self, state: GraphState) -> str:
        if state.get("llm_error") and not state.get("draft_answer") and int(state.get("retries", 0)) <= 1:
            return "retry"
        if state.get("pending_tool_calls"):
            return "tools"
        return "reflect"

    def _execute_tools(self, state: GraphState) -> dict[str, Any]:
        results = list(state.get("tool_results", []))
        messages = list(state.get("messages", []))
        steps = self._steps(state)
        for call in state.get("pending_tool_calls", [])[: self.settings.max_tool_calls_per_step]:
            name = str(call.get("name", ""))
            args = call.get("arguments") or {}
            raw = self.tools.call(name, args)
            payload = {"ok": raw.ok, "payload": raw.payload, "error": raw.error}
            results.append({"id": call.get("id", ""), "name": name,
                            "args": args, "result": payload})
            messages.extend(tool_result_messages([{"id": call.get("id", ""), "result": payload}]))
            steps.append(AgentStep(
                index=len(steps) + 1, loop=int(state.get("loops", 1)), role=name,
                phase="OBSERVE", title=f"工具 {name}",
                detail=(str(raw.payload)[:120] if raw.ok else raw.error[:120]),
                status="ok" if raw.ok else "degraded", duration_ms=0.4,
                tool=name, confidence=0.92 if raw.ok else 0.35,
            ).as_dict())
        return {
            "tool_results": results, "messages": messages,
            "steps": steps, "pending_tool_calls": [],
        }

    def _reflect(self, state: GraphState) -> dict[str, Any]:
        route = _route_from_dict(state.get("route", {}))
        outputs: list[dict[str, Any]] = []
        for step in state.get("plan", []):
            role_value = step.get("role", AgentRole.COORDINATOR.value)
            try:
                role = AgentRole(role_value)
            except ValueError:
                role = AgentRole.COORDINATOR
            tool_name = step.get("tool", "")
            related = [r for r in state.get("tool_results", []) if r.get("name") == tool_name]
            detail = (
                f"{tool_name} 回执 {len(related)} 份：" +
                "; ".join(str(r["result"].get("payload", {}))[:60] for r in related[:2])
                if related else "无直接工具回执，依据检索证据与模型汇总输出"
            )
            outputs.append(AgentOutput(
                role=role, content=detail or state.get("draft_answer", ""),
                confidence=0.8 if related else 0.62,
                citations=[e.get("doc_id", "") for e in state.get("evidence", [])[:2]],
                tool_calls=[r.get("name", "") for r in related],
                needs_more_evidence=len(state.get("evidence", [])) < 2,
            ).as_dict())

        evidence_count = len(state.get("evidence", []))
        confidence = min(0.95, 0.52 + 0.06 * min(5, evidence_count)
                         + 0.035 * len(state.get("tool_results", [])))
        if state.get("llm_error"):
            confidence = min(confidence, 0.45)
        if not state.get("draft_answer"):
            confidence = min(confidence, 0.5)

        warnings = list(state.get("warnings", []))
        risky = [
            r for r in state.get("tool_results", [])
            if r.get("result", {}).get("payload", {}).get("needs_manual_review")
            or r.get("result", {}).get("payload", {}).get("needs_approval")
        ]
        needs_approval = bool(
            risky or confidence < self.settings.approval_confidence_threshold
            or route.needs_clarification
        )
        steps = self._steps(state)
        steps.append(AgentStep(
            index=len(steps) + 1, loop=int(state.get("loops", 1)), role="harness",
            phase="REFLECT", title="反馈评估",
            detail=(f"置信度 {confidence:.2f}，工具回执 {len(state.get('tool_results', []))} 份，"
                    f"审批 {'需要' if needs_approval else '无需'}"),
            status="ok", duration_ms=0.5, confidence=confidence,
        ).as_dict())

        approval_id = str(state.get("approval_id", ""))
        if needs_approval and not approval_id:
            approval = ApprovalRecord(
                new_id("apr"), state.get("task_id", ""),
                "低置信或高风险运营结论人工复核", "pending",
                payload={
                    "thread_id": state.get("thread_id", ""),
                    "task_id": state.get("task_id", ""),
                    "tenant_id": state.get("tenant_id", ""),
                    "query": state.get("query", ""),
                    "draft_answer": state.get("draft_answer", ""),
                    "confidence": confidence,
                },
            )
            self.state_repo.add_approval(approval)
            approval_id = approval.approval_id
            warnings.append(f"已创建人工审批 {approval_id}")

        updated: dict[str, Any] = {
            "agent_outputs": outputs, "confidence": confidence,
            "warnings": warnings, "steps": steps, "needs_approval": needs_approval,
            "approval_id": approval_id,
        }
        if not state.get("draft_answer") and int(state.get("loops", 1)) < self.settings.max_graph_steps:
            updated["pending_tool_calls"] = []
            return updated
        return updated

    def _after_reflect(self, state: GraphState) -> str:
        if not state.get("draft_answer") and int(state.get("loops", 1)) < self.settings.max_graph_steps:
            return "call_model"
        if state.get("needs_approval") and not state.get("approval_decision") and not state.get("final_answer"):
            return "approval"
        return "synthesize"

    def _human_approval(self, state: GraphState) -> dict[str, Any]:
        decision = interrupt({
            "approval_id": state.get("approval_id", ""),
            "subject": "低置信或高风险运营结论人工复核",
            "confidence": state.get("confidence", 0.0),
            "draft_answer": state.get("draft_answer", ""),
        })
        payload = decision if isinstance(decision, dict) else {"approved": bool(decision)}
        approved = bool(payload.get("approved", False))
        decided_by = str(payload.get("decided_by", "human"))
        note = str(payload.get("note", ""))
        record = self.state_repo.update_approval(
            state.get("approval_id", ""),
            "approved" if approved else "rejected", decided_by, note,
        )
        warnings = list(state.get("warnings", []))
        warnings.append(f"人工审批：{'通过' if approved else '驳回'}（{decided_by}）")
        answer = state.get("draft_answer", "")
        if not approved:
            answer = "人工审批已驳回，本轮结论不自动执行。请补充证据或修正后重新发起。"
        _ = record
        return {
            "approval_decision": payload, "warnings": warnings,
            "draft_answer": answer,
        }

    def _synthesize(self, state: GraphState) -> dict[str, Any]:
        task = _task_from_state(state)
        degraded = bool(state.get("llm_error")) or any(
            s.get("status") == "degraded" for s in state.get("steps", [])
        )
        target = TaskStatus.DEGRADED if degraded else TaskStatus.COMPLETED
        task.status = target
        task.append_step(
            loop=int(state.get("loops", 1)), role="harness", phase="SYNTHESIZE",
            title="结论汇总", detail=f"聚合 {len(state.get('agent_outputs', []))} 份 Agent 输出",
            status="ok", duration_ms=0.7, confidence=task.confidence,
        )
        steps = [s.as_dict() for s in task.steps]
        self.state_repo.save_task(TaskRecord(
            task.task_id, task.session_id, task.status.value,
            {"task": task.as_dict(), "thread_id": state.get("thread_id", ""),
             "tool_results": state.get("tool_results", []),
             "approval_id": state.get("approval_id", "")},
        ))
        return {
            "steps": steps, "status": task.status.value,
            "final_answer": state.get("draft_answer", ""),
        }

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self.settings.max_graph_steps * 4,
        }

    def run(self, *, task_id: str, session_id: str, query: str,
            route: RouteDecision, evidence: list[dict[str, Any]],
            session_context: str = "", tenant_id: str = "") -> GraphRunResult:
        thread_id = f"{tenant_id}:{session_id or task_id}" if tenant_id else (session_id or task_id)
        initial: GraphState = {
            "task_id": task_id, "session_id": session_id, "thread_id": thread_id,
            "tenant_id": tenant_id,
            "query": query, "intents": [i.value for i in route.intents],
            "route": route.as_dict(), "evidence": evidence,
            "session_context": session_context,
        }
        output = self.graph.invoke(initial, config=self._config(thread_id))
        return self._to_result(output, thread_id)

    def resume(self, approval_id: str, approved: bool,
               decided_by: str = "human", note: str = "", tenant_id: str = "") -> GraphRunResult:
        record = self.state_repo.get_approval(approval_id)
        if record is None:
            raise ValueError(f"审批记录不存在: {approval_id}")
        if tenant_id and record.payload.get("tenant_id") not in ("", tenant_id):
            raise ValueError("无权处理其他租户的审批")
        if record.status != "pending":
            raise ValueError(f"审批已处理: {record.status}")
        thread_id = str(record.payload.get("thread_id", ""))
        output = self.graph.invoke(
            Command(resume={"approved": approved, "decided_by": decided_by, "note": note}),
            config=self._config(thread_id),
        )
        return self._to_result(output, thread_id)

    def _to_result(self, output: dict[str, Any], thread_id: str) -> GraphRunResult:
        state = {k: v for k, v in output.items() if k != "__interrupt__"}
        task = _task_from_state(state)
        outputs = [
            AgentOutput(
                role=AgentRole(item["role"]), content=item.get("content", ""),
                confidence=float(item.get("confidence", 0.0)),
                citations=list(item.get("citations", [])),
                tool_calls=list(item.get("tool_calls", [])),
                needs_more_evidence=bool(item.get("needs_more_evidence", False)),
                risk_note=item.get("risk_note", ""),
            )
            for item in state.get("agent_outputs", [])
        ]
        return GraphRunResult(
            task=task, outputs=outputs,
            answer=state.get("final_answer") or state.get("draft_answer") or "",
            interrupted="__interrupt__" in output,
            approval_id=state.get("approval_id", ""),
            approval_subject="低置信或高风险运营结论人工复核",
            warnings=list(state.get("warnings", [])),
            tokens=int(state.get("tokens", 0)), model=str(state.get("model", "")),
            tool_results=list(state.get("tool_results", [])), thread_id=thread_id,
        )
