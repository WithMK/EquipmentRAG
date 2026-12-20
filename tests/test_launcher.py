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
