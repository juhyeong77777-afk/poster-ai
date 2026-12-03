import unittest
from poster_reason import solve

class TestReason(unittest.TestCase):
    def test_paths(self):
        for question, deep, expected in [('안녕',False,1),('코드 분석',False,3),('안녕',True,4)]:
            calls=[]
            def fake(messages):
                calls.append(messages)
                return 'answer '+str(len(calls))
            self.assertEqual(solve(fake, [], question, deep), 'answer '+str(expected))
            self.assertEqual(len(calls),expected)
            if deep:
                self.assertNotIn('answer 1',str(calls[1]))
if __name__=='__main__': unittest.main()
