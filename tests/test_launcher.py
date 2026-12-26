from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
import shutil
import sys
from unittest.mock import Mock, patch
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

    def test_missing_ollama_tag_still_starts_management_for_recovery(self):
        with (
            chdir(self.root),
            patch.dict(sys.modules, {"msvcrt": Mock()}),
            patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}),
            patch.object(launcher.socket, "socket"),
            patch.object(launcher.subprocess, "Popen") as spawn,
            patch.object(launcher, "read_url", return_value={"models": [{"name": "other:4b"}]}),
            patch.object(launcher, "run_server") as run,
            self.assertLogs(level="WARNING") as logs,
        ):
            spawn.return_value.pid = 4242
            spawn.return_value.poll.return_value = None
            launcher.serve()
        self.assertIn("Ollama model missing", " ".join(logs.output))
        run.assert_called_once_with()
        spawn.return_value.terminate.assert_called_once_with()
        self.assertFalse((launcher.STATE / "ollama.pid").exists())
        self.assertFalse((launcher.STATE / "service.pid").exists())

    def test_external_runtime_required(self):
        with self.assertRaises(ValueError):
            launcher.configure(launcher.SOURCE)
        self.path.write_text(self.path.read_text(encoding='utf8').replace(
            './db/chroma', '../outside'), encoding='utf8')
        with self.assertRaises(ValueError):
            launcher.configure(self.root)

    def managed(self):
        index = IncrementalDocumentIndexer(launcher.CFG, embedding=FakeEmbedding(), vector_store=FakeStore())
        api = ApiApplication(launcher.CFG, ingestion_root=self.root / 'db/ingestion',
                             ingestion_key='x' * 32, ingestion_indexer=index)
        api.ingestion.start()
        self.addCleanup(api.ingestion.close)
        return api

    def inspect(self, *flags):
        with patch.object(sys, 'argv', ['launcher.py', 'index', '--no-browser', *flags]), \
                patch.object(launcher, 'online', side_effect=AssertionError('unexpected network')), \
                patch.object(launcher.subprocess, 'Popen', side_effect=AssertionError('unexpected server')), \
                redirect_stdout(StringIO()) as output:
            launcher.main('index')
        return json.loads(output.getvalue())

    def test_preview_read_only_and_metadata_updates(self):
        path = self.root / 'documents/02_Equipment/axis.md'
        path.parent.mkdir()
        path.write_text('유닛: AX12\n형번: TK-A12\nprivate-body', encoding='utf8')
        meta = Path(str(path) + '.metadata.yaml')
        meta.write_text('revision: r1\ndocument_status: active\n')
        first = self.inspect('--preview')
        self.assertEqual(first['planned'], {'add': 1})
        self.assertNotIn('private-body', str(first))
        self.assertEqual(self.inspect('--status')['counts'], {})
        self.assertFalse((self.root / 'db/ingestion/ingestion.db').exists())
        api = self.managed()
        self.assertEqual(launcher.scan(api)['planned'], first['planned'])
        db = self.root / 'db/ingestion/ingestion.db'
        previous = db.read_bytes()
        self.assertEqual(self.inspect('--status')['counts'], {'ready': 1})
        self.assertEqual(self.inspect('--preview')['planned'], {'unchanged': 1})
        self.assertEqual(self.inspect('--preview', '--reindex')['planned'], {'reindex': 1})
        meta.write_text('revision: r2\ndocument_status: active\n')
        self.assertEqual(self.inspect('--preview')['planned'], {'metadata': 1})
        self.assertEqual(db.read_bytes(), previous)
        self.assertEqual(launcher.scan(api)['submitted'], 1)
        self.assertEqual(api.ingestion.store.list('station')[0]['metadata']['revision'], 'r2')
        self.assertEqual(launcher.scan(api, force=True, reindex=True)['submitted'], 1)
        self.assertEqual(launcher.scan(api)['submitted'], 0)
        path.unlink()
        self.assertEqual(self.inspect('--preview')['planned'], {'exclude': 1})
        self.assertEqual(launcher.scan(api)['counts']['excluded'], 1)
        path.write_text('유닛: AX12\n형번: TK-A12\nprivate-body', encoding='utf8')
        self.assertEqual(self.inspect('--preview')['planned'], {'restore': 1})
        self.assertEqual(launcher.scan(api)['counts']['ready'], 1)
        path.write_text('new text', encoding='utf8')
        self.assertEqual(self.inspect('--preview')['planned'], {'update': 1})

    def test_invalid_or_unstable_replacement_keeps_existing_document(self):
        api = self.managed()
        file = self.root / 'documents/old.md'
        file.write_text('original')
        self.assertEqual(launcher.scan(api)['counts']['ready'], 1)
        file.unlink()
        new = self.root / 'documents/new.docx'
        new.write_bytes(b'incomplete')
        for report in (launcher.inspect_folder(True), launcher.scan(api)):
            self.assertTrue(report['errors'])
            self.assertEqual(report.get('submitted', 0), 0)
        new.unlink()
        new = self.root / 'documents/new.md'
        new.write_text('saved')
        with patch.object(launcher, 'folder_stamp', side_effect=[['before'], ['after']]):
            self.assertTrue(launcher.scan(api)['errors'])
        with patch.object(launcher, 'read_file', side_effect=[(b'saved', 'one'), (b'edited', 'two')]):
            self.assertTrue(launcher.scan(api)['errors'])
        self.assertEqual(self.inspect('--status')['counts'], {'ready': 1})
        self.assertEqual(launcher.scan(api)['submitted'], 2)
        self.assertEqual(self.inspect('--status')['counts'], {'ready': 1, 'excluded': 1})

    def test_retry_failed_replacement_before_exclusion(self):
        api = self.managed()
        file = self.root / 'documents/A.md'
        file.write_text('working')
        self.assertEqual(launcher.scan(api)['submitted'], 1)
        file.rename(file.with_name('B.md'))
        with patch.object(api.ingestion.indexer, 'prepare_records', side_effect=ValueError('offline')), \
                self.assertLogs(level='ERROR'):
            failed = launcher.scan(api)
        self.assertEqual(failed['counts']['ready'], 1)
        self.assertEqual(failed['counts']['failed'], 1)
        self.assertEqual(launcher.scan(api)['submitted'], 0)
        self.assertEqual(self.inspect('--preview')['planned'], {'retry': 1, 'exclude': 1})
        self.assertEqual(launcher.scan(api, force=True)['submitted'], 2)
        self.assertEqual(self.inspect('--status')['counts'], {'ready': 1, 'excluded': 1})

    def test_failed_new_file_can_still_be_removed(self):
        api = self.managed()
        file = self.root / 'documents/failed.md'
        file.write_text('broken')
        with patch.object(api.ingestion.indexer, 'prepare_records', return_value=[]), self.assertLogs(level='ERROR'):
            self.assertTrue(launcher.scan(api)['errors'])
        file.unlink()
        self.assertEqual(launcher.scan(api)['counts']['excluded'], 1)

    def test_unknown_index_flag_cannot_start_server(self):
        with patch.object(sys, 'argv', ['launcher.py', 'index', '--preveiw']), \
                patch.object(launcher, 'online', side_effect=AssertionError('unexpected server')), \
                self.assertRaises(ValueError):
            launcher.main('index')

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
