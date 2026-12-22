import shutil
import tempfile
import unittest
from pathlib import Path

from app.api import ApiApplication
from app.document_indexer import IncrementalDocumentIndexer
from deploy import launcher
from test_document_indexer import FakeEmbedding, FakeStore


class SharedLauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (self.root / 'config').mkdir()
        (self.root / 'documents').mkdir()
        self.path = self.root / 'config/runtime.yaml'
        shutil.copyfile(launcher.SOURCE / 'config/runtime.example.yaml', self.path)
        launcher.configure(self.root)

    def test_external_runtime_required(self):
        with self.assertRaises(ValueError):
            launcher.configure(launcher.SOURCE)
        self.path.write_text(self.path.read_text(encoding='utf8').replace(
            './db/chroma', '../outside'), encoding='utf8')
        with self.assertRaises(ValueError):
            launcher.configure(self.root)

    def test_managed_lifecycle(self):
        cfg = launcher.CFG
        self.assertEqual(cfg.chromadb.path, self.root / 'db/chroma')
        index = IncrementalDocumentIndexer(cfg, embedding=FakeEmbedding(), vector_store=FakeStore())
        api = ApiApplication(cfg, ingestion_root=self.root / 'db/ingestion',
                             ingestion_key='x' * 32, ingestion_indexer=index)
        api.ingestion.start()
        self.addCleanup(api.ingestion.close)
        file = self.root / 'documents/문서.md'
        file.write_text('alpha', encoding='utf8')
        (file.parent / '~$ignore.md').write_text('temp')
        self.assertEqual(launcher.scan(api)['counts']['ready'], 1)
        self.assertEqual(launcher.scan(api)['submitted'], 0)
        file.write_text('bravo', encoding='utf8')
        self.assertEqual(launcher.scan(api)['submitted'], 1)
        file.unlink()
        self.assertEqual(launcher.scan(api)['counts']['excluded'], 1)
        file.write_text('charlie', encoding='utf8')
        self.assertEqual(launcher.scan(api)['counts']['ready'], 1)
        self.assertEqual(launcher.scan(api)['submitted'], 0)
        self.assertEqual(len(api.ingestion.store.list('station')), 1)

    def test_domain_subtrees_and_sidecar_only_switch(self):
        cfg = launcher.CFG
        vectors = FakeStore()
        index = IncrementalDocumentIndexer(cfg, embedding=FakeEmbedding(), vector_store=vectors)
        api = ApiApplication(cfg, ingestion_root=self.root / 'db/ingestion',
                             ingestion_key='x' * 32, ingestion_indexer=index)
        api.ingestion.start()
        self.addCleanup(api.ingestion.close)
        docs = self.root / 'documents'
        for folder in ('01_Work/팀', '02_Equipment/unit', '03_Reference/사양', 'ignored'):
            path = docs / folder / '공통.md'
            path.parent.mkdir(parents=True)
            path.write_text('Loader', encoding='utf8')
        first = docs / '02_Equipment/unit/공통.md.metadata.yaml'
        first.write_text('document_id: spec\nrevision: r1\ndocument_status: active\n')
        other = docs / '02_Equipment/unit/new.md'
        other.write_text('Loader')
        second = Path(str(other) + '.metadata.yaml')
        second.write_text('document_id: spec\nrevision: r2\n')
        self.assertEqual(launcher.scan(api)['counts']['ready'], 4)
        self.assertEqual({r.metadata.domain for r in vectors.records.values()}, {'work', 'equipment', 'reference'})
        self.assertEqual(launcher.scan(api)['submitted'], 0)
        second.write_text('document_id: spec\nrevision: r2\ndocument_status: active\n')
        with self.assertRaisesRegex(ValueError, "revision conflict"):
            launcher.scan(api)
        first.write_text('document_id: spec\nrevision: r1\ndocument_status: obsolete\nis_latest: false\n')
        self.assertEqual(launcher.scan(api)['submitted'], 2)
        self.assertEqual(len(vectors.records), 4)
        current = [r.metadata.revision for r in vectors.records.values()
                   if r.metadata.family_id == "spec" and r.metadata.is_latest]
        self.assertEqual(current, ['r2'])
        (docs / '01_Work/팀/공통.md').unlink()
        self.assertEqual(launcher.scan(api)['counts']['excluded'], 1)
        self.assertEqual({r.metadata.domain for r in vectors.records.values()}, {'equipment', 'reference'})
