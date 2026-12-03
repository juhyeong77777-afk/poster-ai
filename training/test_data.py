import json, unittest
from pathlib import Path
from fractions import Fraction
from build_data import generate
from evaluate import score
class DataTests(unittest.TestCase):
    def test_disjoint(self):
        tr,te=generate();a=[x['messages'][1]['content'] for x in tr];b=[x['messages'][1]['content'] for x in te];self.assertEqual(len(a),len(set(a)));self.assertEqual(len(b),len(set(b)));self.assertFalse(set(a)&set(b))
    def test_format(self):
        for split in generate():
            for row in split:self.assertEqual([m['role'] for m in row['messages']],['system','user','assistant']);self.assertTrue(all(m['content'].strip() for m in row['messages']))
    def test_generated_math(self):
        import re
        for split in generate():
            for row in split:
                if row['category']!='math':continue
                q=row['messages'][1]['content'];a=row['messages'][2]['content'];n=list(map(int,re.findall(r'\d+',q)))
                expected=Fraction(n[0]*n[1]+n[2]) if '×' in q else Fraction(n[0],n[1])+Fraction(n[2],n[3]);self.assertEqual(Fraction(a),expected)
    def test_reproducible(self):self.assertEqual(generate(),generate())
    def test_files(self):
        for name,rows in zip(('train','holdout'),generate()):self.assertEqual([json.loads(l) for l in (Path(__file__).parent/f'{name}.jsonl').read_text(encoding='utf-8').splitlines()],rows)
    def test_score(self):self.assertTrue(score('123',' 123. '));self.assertFalse(score('12','123'));self.assertFalse(score('X','O'))
if __name__=='__main__': unittest.main()
