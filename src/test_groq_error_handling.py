import contextlib
import json
import os
import sys
import unittest
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from groq import APIConnectionError, APITimeoutError, RateLimitError

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import agent as agent_mod
import answer_verifier as verifier_mod
import api as api_mod


def _make_rate_limit_error(message="Rate limit exceeded"):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    return RateLimitError(
        message,
        response=resp,
        body={"error": {"message": message, "type": "requests", "code": "rate_limit_exceeded"}},
    )


def _make_timeout_error():
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return APITimeoutError(request=req)


def _make_connection_error():
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return APIConnectionError(message="Connection reset", request=req)


def _mock_chat_completion(content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    message.model_dump = lambda exclude_none=True: {
        "role": "assistant",
        "content": content,
    }
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class InMemoryChatStore:
    def __init__(self):
        self.conversations = {}
        self.messages = {}
        self._seq = 0

    def create_conversation(self, title="New chat", conversation_id=None):
        cid = (conversation_id or str(uuid.uuid4())).strip()
        if cid not in self.conversations:
            now = datetime.now(timezone.utc).isoformat()
            self.conversations[cid] = {
                "id": cid,
                "session_id": cid,
                "title": title or "New chat",
                "created_at": now,
                "updated_at": now,
            }
            self.messages[cid] = []
        return self.get_conversation(cid)

    def ensure_conversation(self, conversation_id, initial_title="New chat"):
        return self.create_conversation(title=initial_title, conversation_id=conversation_id)

    def get_conversation(self, conversation_id):
        conv = self.conversations.get(conversation_id)
        if not conv:
            return None
        return {**conv, "message_count": len(self.messages[conversation_id])}

    def get_messages(self, conversation_id):
        if conversation_id not in self.conversations:
            return None
        return [
            {k: v for k, v in m.items() if k != "_seq"}
            for m in sorted(self.messages[conversation_id], key=lambda x: x["_seq"])
        ]

    def save_message(
        self,
        conversation_id,
        role,
        content,
        sources=None,
        status="complete",
        client_request_id=None,
        message_id=None,
        auto_create=False,
    ):
        if conversation_id not in self.conversations:
            if not auto_create:
                return None
            self.create_conversation(title=content, conversation_id=conversation_id)
        if client_request_id:
            for m in self.messages[conversation_id]:
                if m["role"] == role and m["client_request_id"] == client_request_id:
                    return {k: v for k, v in m.items() if k != "_seq"}
        self._seq += 1
        now = datetime.now(timezone.utc).isoformat()
        msg = {
            "_seq": self._seq,
            "id": message_id or str(uuid.uuid4()),
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "sources": list(sources or []),
            "status": status,
            "client_request_id": client_request_id,
            "created_at": now,
        }
        self.messages[conversation_id].append(msg)
        return {k: v for k, v in msg.items() if k != "_seq"}

    def get_agent_history(self, conversation_id, limit=10):
        msgs = self.get_messages(conversation_id) or []
        return [
            {"role": m["role"], "content": m["content"]}
            for m in msgs
            if m["status"] == "complete"
        ][-limit:]


class TestAnswerVerifierErrorHandling(unittest.TestCase):
    SAMPLE_EVIDENCE = [
        {
            "document": "Employees receive 18 paid leave days per calendar year.",
            "metadata": {"source": "AICompany_Employee_Policy.pdf", "page": 3},
        }
    ]

    def _build_verifier(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "openai/gpt-oss-20b"}):
            with patch.object(verifier_mod, "Groq") as mock_groq:
                mock_client = MagicMock()
                mock_groq.return_value = mock_client
                verifier = verifier_mod.AnswerVerifier()
                return verifier, mock_groq, mock_client

    def test_client_disables_automatic_retries(self):
        _, mock_groq, _ = self._build_verifier()
        mock_groq.assert_called_once()
        kwargs = mock_groq.call_args.kwargs
        self.assertEqual(kwargs.get("max_retries"), 0)
        self.assertEqual(kwargs.get("timeout"), 30.0)

    def test_rate_limit_error_propagates(self):
        verifier, _, client = self._build_verifier()
        client.chat.completions.create.side_effect = _make_rate_limit_error()
        with self.assertRaises(RateLimitError):
            verifier.verify("Employees receive 18 paid leave days.", self.SAMPLE_EVIDENCE)

    def test_timeout_error_propagates(self):
        verifier, _, client = self._build_verifier()
        client.chat.completions.create.side_effect = _make_timeout_error()
        with self.assertRaises(APITimeoutError):
            verifier.verify("Employees receive 18 paid leave days.", self.SAMPLE_EVIDENCE)

    def test_connection_error_propagates(self):
        verifier, _, client = self._build_verifier()
        client.chat.completions.create.side_effect = _make_connection_error()
        with self.assertRaises(APIConnectionError):
            verifier.verify("Employees receive 18 paid leave days.", self.SAMPLE_EVIDENCE)

    def test_invalid_json_still_returns_fallback(self):
        verifier, _, client = self._build_verifier()
        client.chat.completions.create.return_value = _mock_chat_completion(content="not-json")
        result = verifier.verify("Employees receive 18 paid leave days.", self.SAMPLE_EVIDENCE)
        self.assertEqual(result["verified_answer"], verifier.fallback_response)
        self.assertFalse(result["is_fully_supported"])

    def test_valid_verification_succeeds(self):
        verifier, _, client = self._build_verifier()
        payload = json.dumps({
            "results": [
                {
                    "index": 0,
                    "supported": True,
                    "evidence_ids": ["E1"],
                    "reason": "Directly supported.",
                }
            ],
            "conflicts": [],
        })
        client.chat.completions.create.return_value = _mock_chat_completion(content=payload)
        result = verifier.verify("Employees receive 18 paid leave days.", self.SAMPLE_EVIDENCE)
        self.assertTrue(result["is_fully_supported"])
        self.assertEqual(result["supported_count"], 1)
        self.assertIn(
            "[Source: AICompany_Employee_Policy.pdf, page 3]",
            result["verified_answer"],
        )


class TestAgentAndApiErrorPropagation(unittest.TestCase):
    EVIDENCE_RESULT = {
        "status": "success",
        "results": [
            {
                "document": "Employees receive 18 paid leave days per calendar year.",
                "metadata": {"source": "AICompany_Employee_Policy.pdf", "page": 3},
                "rerank_score": 1.0,
                "cosine_distance": 0.4,
            }
        ],
    }

    def setUp(self):
        self.store = InMemoryChatStore()
        self.mock_retriever = SimpleNamespace(
            documents=["Employees receive 18 paid leave days per calendar year."],
            metadatas=[{"source": "AICompany_Employee_Policy.pdf", "page": 3}],
            lightweight=True,
            reranker=SimpleNamespace(model=None, lightweight=True),
            embedding_generator=SimpleNamespace(model_id="hash-v1-384"),
            vector_store=SimpleNamespace(get_collection_count=lambda: 1, close=lambda: None),
        )
        self.mock_tools = MagicMock()
        self.mock_tools.search_company_policies_with_evidence.return_value = self.EVIDENCE_RESULT

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "openai/gpt-oss-20b"}):
            with patch.object(agent_mod, "Groq") as mock_agent_groq, patch.object(
                verifier_mod, "Groq"
            ) as mock_verifier_groq:
                self.agent_groq_mock = mock_agent_groq
                self.agent_client = MagicMock()
                mock_agent_groq.return_value = self.agent_client
                self.verifier_client = MagicMock()
                mock_verifier_groq.return_value = self.verifier_client

                self.test_agent = agent_mod.AgentToolCaller(
                    retriever=self.mock_retriever,
                    compressor=MagicMock(),
                    company_tools=self.mock_tools,
                )

        self._orig_agent = api_mod.agent
        self._orig_store = api_mod.chat_store
        self._orig_retriever = api_mod.retriever
        self._orig_lifespan = api_mod.app.router.lifespan_context

        api_mod.agent = self.test_agent
        api_mod.chat_store = self.store
        api_mod.retriever = self.mock_retriever
        api_mod.app.router.lifespan_context = lambda app: contextlib.nullcontext()
        self.http = TestClient(api_mod.app)

    def tearDown(self):
        api_mod.agent = self._orig_agent
        api_mod.chat_store = self._orig_store
        api_mod.retriever = self._orig_retriever
        api_mod.app.router.lifespan_context = self._orig_lifespan

    def _queue_successful_turn(self):
        self.agent_client.chat.completions.create.side_effect = [
            _mock_chat_completion(content=None, tool_calls=[]),
            _mock_chat_completion(content="Employees receive 18 paid leave days per calendar year."),
        ]
        self.verifier_client.chat.completions.create.side_effect = [
            _mock_chat_completion(
                content=json.dumps({
                    "results": [
                        {
                            "index": 0,
                            "supported": True,
                            "evidence_ids": ["E1"],
                            "reason": "Directly supported.",
                        }
                    ],
                    "conflicts": [],
                })
            )
        ]

    def _parse_sse(self, resp):
        events = []
        cur_event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and cur_event:
                events.append((cur_event, json.loads(line.split(":", 1)[1].strip())))
                cur_event = None
        return events

    def test_agent_client_disables_retries(self):
        self.agent_groq_mock.assert_called_once()
        kwargs = self.agent_groq_mock.call_args.kwargs
        self.assertEqual(kwargs.get("max_retries"), 0)
        self.assertEqual(kwargs.get("timeout"), 30.0)

    def test_success_then_verifier_429_preserves_history_and_sources(self):
        cid = self.http.post("/conversations", json={"title": "New chat"}).json()["id"]

        # Turn 1: succeeds and persists answer + source
        self._queue_successful_turn()
        r1 = self.http.post(
            "/ask",
            json={
                "question": "How many annual leaves?",
                "session_id": cid,
                "client_request_id": "turn-1",
            },
        )
        self.assertEqual(r1.status_code, 200)
        expected_sources = [{"source": "AICompany_Employee_Policy.pdf", "page": 3}]
        self.assertEqual(r1.json()["sources"], expected_sources)
        self.assertEqual(len(self.store.get_messages(cid)), 2)

        # Turn 2: tool/answer succeed, AnswerVerifier hits daily RPD 429
        self.agent_client.chat.completions.create.side_effect = [
            _mock_chat_completion(content=None, tool_calls=[]),
            _mock_chat_completion(content="Employees receive 18 paid leave days per calendar year."),
        ]
        self.verifier_client.chat.completions.create.side_effect = _make_rate_limit_error(
            "Rate limit reached on requests per day (RPD): Limit 100, Used 100, Requested 1."
        )

        r2 = self.http.post(
            "/ask",
            json={
                "question": "Repeat annual leave policy",
                "session_id": cid,
                "client_request_id": "turn-2",
            },
        )
        self.assertEqual(r2.status_code, 429)
        self.assertIn("usage limit", r2.json()["detail"].lower())
        self.assertNotIn("verify sufficient", r2.json()["detail"].lower())

        # Prior completed assistant message, agent history, and source metadata preserved
        msgs = self.store.get_messages(cid)
        assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
        self.assertEqual(len(assistant_msgs), 1)
        self.assertEqual(assistant_msgs[0]["sources"], expected_sources)
        self.assertEqual(self.test_agent.last_sources_by_session[cid], expected_sources)
        self.assertEqual(len(self.test_agent.conversation_histories[cid]), 2)

    def test_ask_stream_verifier_errors_emit_error_and_do_not_save_assistant(self):
        cases = [
            (_make_rate_limit_error("Short TPM limit"), "rate-limited"),
            (_make_rate_limit_error("Limit 100 requests per day (RPD)"), "usage limit"),
            (_make_timeout_error(), "timed out"),
            (_make_connection_error(), "could not reach"),
        ]
        for exc, expected_phrase in cases:
            with self.subTest(expected_phrase=expected_phrase):
                cid = self.http.post("/conversations", json={"title": "New chat"}).json()["id"]
                self.agent_client.chat.completions.create.side_effect = [
                    _mock_chat_completion(content=None, tool_calls=[]),
                    _mock_chat_completion(content="Employees receive 18 paid leave days."),
                ]
                self.verifier_client.chat.completions.create.side_effect = exc

                with self.http.stream(
                    "POST",
                    "/ask/stream",
                    json={
                        "question": "Annual leave?",
                        "session_id": cid,
                        "client_request_id": f"req-{uuid.uuid4().hex}",
                    },
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    events = self._parse_sse(resp)

                self.assertEqual(events[0][0], "metadata")
                self.assertEqual(events[-1][0], "error")
                self.assertIn(expected_phrase, events[-1][1]["message"].lower())
                self.assertFalse(any(name == "token" for name, _ in events))

                # Must NOT persist any failed/fallback assistant message
                msgs = self.store.get_messages(cid)
                self.assertEqual([m["role"] for m in msgs], ["user"])

    def test_ask_timeout_and_connection_status_codes(self):
        self.agent_client.chat.completions.create.side_effect = _make_timeout_error()
        r_to = self.http.post("/ask", json={"question": "Timeout check"})
        self.assertEqual(r_to.status_code, 504)

        self.agent_client.chat.completions.create.side_effect = _make_connection_error()
        r_conn = self.http.post("/ask", json={"question": "Connection check"})
        self.assertEqual(r_conn.status_code, 503)

    def test_ask_stream_success_persists_verified_answer(self):
        cid = self.http.post("/conversations", json={"title": "New chat"}).json()["id"]
        self._queue_successful_turn()

        with self.http.stream(
            "POST",
            "/ask/stream",
            json={
                "question": "How many annual leaves?",
                "session_id": cid,
                "client_request_id": "stream-ok",
            },
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            events = self._parse_sse(resp)

        names = [name for name, _ in events]
        self.assertEqual(names[0], "metadata")
        self.assertIn("token", names)
        self.assertIn("sources", names)
        self.assertEqual(names[-1], "done")

        msgs = self.store.get_messages(cid)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual(
            msgs[1]["sources"],
            [{"source": "AICompany_Employee_Policy.pdf", "page": 3}],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
