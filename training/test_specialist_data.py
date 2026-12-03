import unittest, tempfile, json
from pathlib import Path
from build_specialists import examples
from build_vision import build
class DataTests(unittest.TestCase):
    def test_data(self):
        a,b=examples();self.assertEqual(len(a),101);self.assertEqual(len(b),6)
    def test_vision(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'media';a,b=build(out);self.assertGreaterEqual(a,16);self.assertGreaterEqual(b,8)
            for n in ('train','holdout'):
                for r in json.loads((out/f'{n}.json').read_text()):self.assertTrue((out/(r.get('image') or r['video'])).is_file())
