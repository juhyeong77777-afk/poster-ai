import tempfile
import unittest
from pathlib import Path
from continuous_books import candidates, choose, write_state
from book_corpus import read_books
import json

class ContinuousTests(unittest.TestCase):
    def test_priority(self):
        items=[('fiction',Path('a'), '1'),('science',Path('b'),'2')]
        self.assertEqual(choose(items,{})[0],'science')
        self.assertEqual(choose(items,{'science':10})[0],'fiction')
        self.assertIsNone(choose([],{}))
    def test_exclude_and_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'science').mkdir();p=root/'science'/'one.txt';p.write_text('original educational example '*30)
            rows=read_books(p);self.assertEqual(len(rows),1)
            self.assertEqual(len(candidates(root,set())),1)
            self.assertEqual(candidates(root,{rows[0][0]}),[])
    def test_save(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.json';write_state(path,{'a':1});write_state(path,{'a':2});self.assertEqual(json.loads(path.read_text()),{'a':2})
if __name__=='__main__': unittest.main()
