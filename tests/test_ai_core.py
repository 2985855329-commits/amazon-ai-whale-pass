"""第一优先级 AI 主线回归测试：Function Calling / LangGraph / 审批 / Listing 生成。"""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from backend.application.dto import ListingGenerateCommand
from backend.bootstrap import container
from backend.config import settings
from backend.domain.agent import ITool, PlannerService, ToolResult, ToolSubsystem
from backend.domain.intent import IntentType, RouteDecision
from backend.infrastructure.function_calling import (
    extract_json, local_tool_plan, openai_tools, parse_tool_calls,
)
from backend.infrastructure.langgraph_flow import LangGraphAgentFlow
from backend.infrastructure.llm import GenerationRequest, LocalQwenAdapter
from backend.infrastructure.llm_remote import RemoteLLMAdapter
from backend.infrastructure.persistence import SQLiteStateRepository


class _DemoTool(ITool):
    name = "asin_lookup"
    description = "demo"

    def __init__(self, needs_review: bool = False) -> None:
        self.calls = 0
        self.needs_review = needs_review

    def invoke(self, args: dict) -> ToolResult:
        self.calls += 1
        return ToolResult(True, {"title": "Demo Product", "needs_manual_review": self.needs_review})


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self._payload


class FunctionCallingTest(unittest.TestCase):
    def test_openai_tools_schema(self):
        tools = openai_tools(["asin_lookup"])
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "asin_lookup")
        self.assertIn("query", tools[0]["function"]["parameters"]["properties"])

    def test_parse_tool_calls(self):
        message = {"tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "asin_lookup", "arguments": '{"query":"B09"}'},
        }]}
        calls = parse_tool_calls(message)
        self.assertEqual(calls[0]["name"], "asin_lookup")
        self.assertEqual(calls[0]["arguments"]["query"], "B09")

    def test_local_tool_plan(self):
        calls = local_tool_plan("查一下 ASIN B09B8V1LZ3", openai_tools())
        self.assertEqual(calls[0]["name"], "asin_lookup")

    def test_extract_json_from_markdown(self):
        parsed = extract_json('```json\n{"title":"T","bullets":[]}\n```')
        self.assertEqual(parsed["title"], "T")


class RemoteLLMRetryTest(unittest.TestCase):
    def test_retry_then_success(self):
        adapter = RemoteLLMAdapter("https://api.example.com/v1", "k", "demo",
                                   max_retries=2, retry_backoff=0)
        payload = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with patch("backend.infrastructure.llm_remote.urllib.request.urlopen",
                   side_effect=[urllib.error.URLError("network"), _FakeResponse(payload)]):
            result = adapter.generate(GenerationRequest(query="hi", intents=()))
        self.assertEqual(result.answer, "ok")


class LangGraphFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "graph.sqlite3")
        self.repo = SQLiteStateRepository(self.db_path)
        self.flows: list[LangGraphAgentFlow] = []

    def tearDown(self) -> None:
        for flow in self.flows:
            flow.close()
        self.repo.close()
        self.tmp.cleanup()

    def _flow(self, *, needs_review: bool = False, threshold: float = 0.1) -> tuple[LangGraphAgentFlow, _DemoTool]:
        tool = _DemoTool(needs_review)
        tools = ToolSubsystem()
        tools.register(tool)
        flow_settings = replace(
            settings, agent_db_path=self.db_path, approval_confidence_threshold=threshold,
            max_graph_steps=4,
        )
        flow = LangGraphAgentFlow(
            flow_settings, LocalQwenAdapter(), tools, PlannerService(), self.repo,
        )
        self.flows.append(flow)
        return flow, tool

    @staticmethod
    def _route() -> RouteDecision:
        return RouteDecision(
            strategy="single", intents=(IntentType.LISTING_OPTIMIZATION,),
            collections=("listing_playbook",), agents=("warehouse",),
            needs_clarification=False, reason="test",
        )

    def test_graph_calls_tool_and_synthesizes(self):
        flow, tool = self._flow()
        result = flow.run(task_id="t1", session_id="s1", query="标题 listing",
                          route=self._route(), evidence=[])
        self.assertGreaterEqual(tool.calls, 1)
        self.assertTrue(result.answer)
        self.assertFalse(result.interrupted)

    def test_graph_interrupt_and_resume(self):
        flow, _ = self._flow(needs_review=True, threshold=0.99)
        result = flow.run(task_id="t2", session_id="s2", query="标题 listing",
                          route=self._route(), evidence=[])
        self.assertTrue(result.interrupted)
        self.assertTrue(result.approval_id)
        self.assertEqual(self.repo.get_approval(result.approval_id).status, "pending")
        resumed = flow.resume(result.approval_id, True, "tester", "ok")
        self.assertFalse(resumed.interrupted)
        self.assertTrue(resumed.answer)
        self.assertEqual(self.repo.get_approval(result.approval_id).status, "approved")


class BusinessDataTest(unittest.TestCase):
    def test_offline_sync_and_analytics(self):
        result = container.data_sync.execute("products")
        self.assertGreater(result["synced"], 0)
        self.assertTrue(result["source"].startswith("offline"))
        analytics = container.business_data.analytics()["analytics"]
        self.assertGreater(analytics["products"], 0)
        self.assertGreater(analytics["revenue"], 0)
        self.assertEqual(len(container.business_data.list("listings", 2)["items"]), 2)

    def test_sp_api_client_requires_credentials(self):
        from backend.infrastructure.external.sp_api import build_sp_api_client

        client = build_sp_api_client(replace(settings, sp_api_client_id=""))
        self.assertFalse(client.configured)


class EnterpriseInfrastructureTest(unittest.TestCase):
    def test_sync_task_dispatcher(self):
        from backend.infrastructure.tasks import TaskDispatcher, register_task

        @register_task("unit_echo")
        def echo(payload: dict) -> dict:
            return payload

        dispatcher = TaskDispatcher()
        self.assertEqual(dispatcher.provider, "sync-fallback")
        self.assertEqual(dispatcher.delay("unit_echo", {"x": 1})["result"], {"x": 1})

    def test_tenant_auth_middleware(self):
        import asyncio

        from starlette.requests import Request
        from starlette.responses import Response

        from backend.interfaces.http.middleware import TenantAuthMiddleware

        class FakeSettings:
            auth_enabled = True
            api_keys = "key-a:tenant-a"
            tenant_header = "x-tenant-id"

        middleware = TenantAuthMiddleware(app=None, settings=FakeSettings())

        async def call_next(request):
            return Response("ok")

        scope = {
            "type": "http", "method": "POST", "path": "/api/v1/chat",
            "headers": [(b"x-api-key", b"key-a")], "query_string": b"",
            "scheme": "http", "server": ("test", 80), "client": ("test", 123),
        }
        request = Request(scope)
        response = asyncio.run(middleware.dispatch(request, call_next))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(request.state.tenant_id, "tenant-a")

        bad_scope = {**scope, "headers": [(b"x-api-key", b"wrong")]}
        bad_request = Request(bad_scope)
        bad_response = asyncio.run(middleware.dispatch(bad_request, call_next))
        self.assertEqual(bad_response.status_code, 401)


class RetrievalEvaluationTest(unittest.TestCase):
    def test_repeatable_report(self):
        report = container.retrieval_eval.execute(k=3)
        self.assertEqual(report["aggregates"]["case_count"], 18)
        self.assertIn("recall_at_k", report["aggregates"])
        self.assertIn("mrr", report["aggregates"])
        self.assertIn("faithfulness", report["aggregates"])
        self.assertIn("embedding", report["providers"])


class ListingGenerationTest(unittest.TestCase):
    def test_local_listing_optimization(self):
        result = container.listing.execute(ListingGenerateCommand(
            query="wireless headphones", product_hint="B09B8V1LZ3",
        ))
        self.assertTrue(result["title"])
        self.assertEqual(len(result["bullets"]), 5)
        self.assertNotIn("best", result["title"].lower())
        self.assertIn("compliance", result)


if __name__ == "__main__":
    unittest.main()
