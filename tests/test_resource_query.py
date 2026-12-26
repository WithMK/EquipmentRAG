"""One embedding per provider per retrieval, with independent Chroma lookups."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from app.config import load_config
from app.embedding.query import query_scope, query_vector
from app.rag_service import RagError, RagService, UnifiedSearchFilters
from app.retrieval.document_retriever import DocumentRetriever, DocumentSearchFilters
from app.search import CodeSearchFilters, SemanticCodeSearch
from deploy import launcher


class QueryTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config(launcher.SOURCE / "config/qwen27b-32k.example.yaml", reranker="off")
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.cfg = replace(cfg, chromadb=replace(cfg.chromadb, path=self.root))
        self.code = SimpleNamespace(search=Mock(return_value=[]))
        self.docs = SimpleNamespace(search=Mock(return_value=[]))
        self.fts = SimpleNamespace(search=Mock(return_value=[]))
        self.encoder = SimpleNamespace(embed_query=Mock(return_value=[1., 0.]))

    def service(self, kind, other=None):
        return RagService(self.cfg, source_type=kind, lexical_store=self.fts,
                          code_search=SemanticCodeSearch(self.cfg, embedding=self.encoder, vector_store=self.code),
                          document_search=DocumentRetriever(self.cfg, embedding=other or self.encoder,
                                                            vector_store=self.docs))

    def test_all_reuses_one_vector_without_merging_filters_or_store_calls(self):
        filters = UnifiedSearchFilters(CodeSearchFilters("machine", repository="code-r1"),
                                       DocumentSearchFilters(equipment="machine", project="doc-r2"))
        service = self.service("all")
        service.retrieve(" AX12 모터 형번 ", filters=filters)
        self.encoder.embed_query.assert_called_once_with("AX12 모터 형번")
        self.assertEqual(self.fts.search.call_count, 2)
        for store, scope in [(self.code, filters.code), (self.docs, filters.document)]:
            first, exact = store.search.call_args_list
            for call in (first, exact):
                self.assertEqual(call.args[0], [1., 0.])
                self.assertEqual(call.kwargs["where"], scope.to_chroma())
            self.assertNotIn("where_document", first.kwargs)
            self.assertEqual(exact.kwargs["where_document"], {"$contains": "AX12"})
        service.retrieve("AX12 모터 형번", filters=filters)
        self.assertEqual(self.encoder.embed_query.call_count, 2)

    def test_separate_encoders_and_in_place_normalization(self):
        other = SimpleNamespace(embed_query=Mock(return_value=[2., 3.]))
        seen = []

        def mutate(vector, *args, **kwargs):
            seen.append(vector.copy())
            vector.clear()
            return []

        self.code.search.side_effect = mutate
        self.service("all", other).retrieve("CheckVacuum")
        self.assertEqual(seen, [[1., 0.], [1., 0.]])
        self.assertEqual(self.docs.search.call_args.args[0], [2., 3.])
        for provider in [self.encoder, other]:
            provider.embed_query.assert_called_once_with("CheckVacuum")

    def test_exception_and_pending_marker_do_not_bypass_checks(self):
        service = self.service("document")
        self.docs.search.side_effect = ValueError("unavailable")
        with self.assertRaises(RagError):
            service.retrieve("AX12")
        self.docs.search.side_effect = None
        service.retrieve("AX12")
        self.assertEqual(self.encoder.embed_query.call_count, 2)

        def mark(*args, **kwargs):
            (self.root / ".document-index.pending").touch()
            return []

        self.docs.search.side_effect = mark
        with self.assertRaisesRegex(RagError, "Incomplete"):
            service.retrieve("AX12")
        self.assertEqual(self.encoder.embed_query.call_count, 3)

    def test_concurrent_requests_and_nested_scopes_do_not_share(self):
        gate = Barrier(2, timeout=5)

        def encode(query):
            gate.wait()
            return [1.]

        self.encoder.embed_query.side_effect = encode
        service = self.service("all")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(service.retrieve, ["AX12", "AX12"]))
        self.assertEqual(self.encoder.embed_query.call_count, 2)
        self.encoder.embed_query.side_effect = [[1.], [2.], [3.], [4.]]
        with query_scope():
            self.assertEqual(query_vector(self.encoder, "AX12"), [1.])
            self.assertEqual(query_vector(self.encoder, "AX120"), [2.])
            with query_scope():
                self.assertEqual(query_vector(self.encoder, "AX12"), [3.])
            self.assertEqual(query_vector(self.encoder, "AX12"), [1.])
        self.assertEqual(query_vector(self.encoder, "AX12"), [4.])
