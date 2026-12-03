import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from cloud_job import command, export, init, paths, preflight, status


class CloudJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'volume'
        init(self.root)
        self.approved, self.heldout, self.runs = paths(self.root)
        self.model = 'Qwen/Qwen2.5-1.5B-Instruct'

    def test_paths_and_finite_command(self):
        self.assertTrue((self.approved / 'science').is_dir())
        self.assertIn('--exit-when-empty', command(self.root, self.model, 1, 256))
        for h in (0, 25, float('nan')):
            with self.assertRaises(ValueError): command(self.root, self.model, h, 256)
        with self.assertRaises(ValueError): paths(Path('relative'))

    def test_empty_and_pending(self):
        (self.heldout / 'eval.txt').write_text('Independent evaluation example. ' * 30)
        self.assertFalse(preflight(self.root, self.model, 256))
        (self.approved / 'science' / 'book.txt').write_text('New licensed training example. ' * 30)
        self.assertEqual(status(self.root)['pending_books'], 1)
        self.assertEqual(status(self.root)['accepted_books'], 0)

    def test_stop_and_lock(self):
        (self.runs / 'STOP').touch()
        with self.assertRaisesRegex(ValueError, 'STOP'): preflight(self.root, self.model, 256)
        (self.runs / 'STOP').unlink()
        (self.runs / 'continuous.lock').mkdir()
        with self.assertRaisesRegex(ValueError, 'lock'): preflight(self.root, self.model, 256)
        self.assertTrue(status(self.root)['lock_present_not_proof_of_running'])

    def test_export_only_candidate(self):
        with self.assertRaises(ValueError): export(self.root, self.root / 'x.zip')
        run = self.runs / 'book-a' / 'run'
        adapter = run / 'adapter'
        adapter.mkdir(parents=True)
        (adapter / 'adapter_model.safetensors').write_bytes(b'test fixture not real weights')
        (adapter / 'adapter_config.json').write_text('{}')
        (adapter / 'private.txt').write_text('exclude me')
        (run / 'book_training.json').write_text('{}')
        (self.runs / 'state.json').write_text(json.dumps({'records': {}, 'latest': 'book-a/run'}))
        target = self.root / 'x.zip'
        export(self.root, target)
        with zipfile.ZipFile(target) as z:
            self.assertEqual(set(z.namelist()), {'adapter/adapter_config.json', 'adapter/adapter_model.safetensors', 'book_training.json'})
        with self.assertRaises(FileExistsError): export(self.root, target)

    def test_cuda_unavailable(self):
        (self.heldout / 'eval.txt').write_text('Independent evaluation example. ' * 30)
        (self.approved / 'math' / 'book.txt').write_text('New licensed training example. ' * 30)
        import types, sys
        fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        with patch('cloud_job.shutil.disk_usage', return_value=types.SimpleNamespace(free=10*1024**3)), patch.dict(sys.modules, {'torch': fake}):
            with self.assertRaisesRegex(RuntimeError, 'CUDA'): preflight(self.root, self.model, 256)
        self.assertFalse((self.runs / 'state.json').exists())

if __name__ == '__main__': unittest.main()
