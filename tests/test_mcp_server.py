"""Smoke test a real MCP subprocess and HTTP server, without a model or external network."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from app.api import ApiApplication, EquipmentRagHttpServer
from test_api import _config, _FakeService

HAS_MCP = importlib.util.find_spec("mcp") is not None


async def exercise_client(app, *, key="", query="CheckVacuum", kind="all",
                          draft="CheckVacuum() [C1]", wrong="CheckVacuumExtra() [C1]"):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    with EquipmentRagHttpServer(("127.0.0.1", 0), app) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            args = ["-m", "app.mcp_server", "--url", "http://127.0.0.1:%s" % http.server_port]
            if not key:
                args.append("--local")
            params = StdioServerParameters(
                command=os.getenv("EQUIPMENT_MCP_PYTHON", sys.executable), args=args,
                cwd=str(Path(__file__).resolve().parents[1]),
                env={"EQUIPMENT_RAG_API_KEY": key, "PYTHONUTF8": "1"},
            )
            async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools

                async def call(name, **args):
                    reply = await session.call_tool(name, args)
                    if reply.isError:
                        raise AssertionError(reply.content)
                    return reply.structuredContent

                scope = await call("get_scope")
                data = await call("search_knowledge", query=query, source_type=kind)
                detail = await call("get_evidence", evidence_id=data["sources"][0]["evidence_id"])
                unknown = await call("get_evidence", evidence_id=data["retrieval_id"] + ".D999")
                async def verify(answer):
                    return await call("verify_evidence", retrieval_id=data["retrieval_id"], answer=answer)

                return tools, scope, data, detail, unknown, await verify(draft), await verify(wrong)
        finally:
            http.shutdown()
            thread.join(timeout=5)


@unittest.skipUnless(HAS_MCP, "Optional requirements-mcp.txt")
class McpTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_round_trip(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        app = ApiApplication(_config(root), service_factory=lambda *_: _FakeService())
        tools, scope, data, detail, unknown, valid, invalid = await exercise_client(app)
        self.assertEqual({t.name for t in tools},
                         {"get_scope", "search_knowledge", "get_evidence", "verify_evidence"})
        self.assertTrue(all(t.annotations.readOnlyHint for t in tools))
        self.assertEqual(scope["scope"]["mode"], "local")
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual(data["sources"][0], detail["source"])
        self.assertEqual(unknown["status"], "NOT_FOUND")
        self.assertEqual(valid["status"], "PASS")
        self.assertEqual(invalid["status"], "REJECT")
        self.assertEqual(invalid["issues"][0]["code"], "IDENTIFIER_MISMATCH")

    async def test_operator_controls_auth_and_network(self):
        from app.mcp_server import build_server
        for url, key, local in (("http://127.0.0.1:8765", "", False),
                                ("http://server.test", "k"*32, False),
                                ("https://server.test", "", True),
                                ("https://name@server.test", "k"*32, False)):
            with self.subTest(url=url), self.assertRaises(ValueError):
                build_server(url, key, local=local)

    async def test_never_return_server_error_body_or_downgrade(self):
        import httpx
        from app.mcp_server import build_server
        server = build_server("http://127.0.0.1:8765", "k"*32)
        for status, expected in ((401, "ACCESS_DENIED"), (403, "ACCESS_DENIED"), (429, "BUSY"),
                                 (503, "SERVICE_UNAVAILABLE"), (200, "ACCESS_DENIED")):
            with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(
                    status, json={"debug": "private"})):
                _, result = await server.call_tool("search_knowledge", {"query": "test"})
                self.assertEqual(result, {"status": expected})

    async def test_context_usage_is_forwarded_only_when_supplied(self):
        import httpx
        from app.mcp_server import build_server
        server = build_server("http://127.0.0.1:8765", "", local=True)
        with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(
                200, json={"status": "SUCCESS"})) as post:
            await server.call_tool("search_knowledge", {"query": "test"})
            self.assertNotIn("used_tokens", post.call_args.kwargs["json"])
            for used in (0, 27000):
                await server.call_tool("search_knowledge", {"query": "test", "used_tokens": used})
                self.assertEqual(post.call_args.kwargs["json"]["used_tokens"], used)

    async def test_verify_requires_a_bound_complete_response(self):
        import httpx
        from app.mcp_server import build_server
        server = build_server("http://127.0.0.1:8765", "k"*32)
        payload = {"retrieval_id": "a"*32, "answer": "500ms [S1]"}
        reply = dict(scope={"project": "lab"}, status="PASS", method="rules",
                     retrieval_id="a"*32, evidence_ids=["a"*32 + ".S1"], issues=[])
        for change in (dict(retrieval_id="b"*32), dict(issues=[{}]), dict(evidence_ids=[])):
            with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(
                    200, json={**reply, **change})):
                _, result = await server.call_tool("verify_evidence", payload)
                self.assertEqual(result, {"status": "SERVICE_UNAVAILABLE"})
