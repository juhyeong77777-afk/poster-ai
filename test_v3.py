import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen
import poster_library as lib
import poster_chat
import server
from poster_math import calculate

class V3(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=patch.object(lib,'DB',Path(self.tmp.name)/'test.sqlite')
        self.db.start()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.db.stop)

    def test_library(self):
        a=lib.ingest('과학.txt','광합성은 빛 에너지를 사용한다. 엽록체에서 일어난다.'.encode())
        self.assertFalse(a['duplicate'])
        self.assertTrue(lib.ingest('복사.txt','광합성은 빛 에너지를 사용한다. 엽록체에서 일어난다.'.encode())['duplicate'])
        self.assertEqual(lib.catalog()['count'],1)
        self.assertEqual(lib.retrieve('광합성')[0]['title'],'과학.txt')
        self.assertFalse(lib.retrieve('unrelatedxyz'))
        lib.remove(lib.catalog()['books'][0]['id'])
        self.assertEqual(lib.catalog()['count'],0)
        self.assertFalse(lib.retrieve('광합성'))

    def test_math(self):
        for question, expected in [('2+3*4','14'),('2^10','1024'),('0.1+0.2','3/10 (약 0.3)'),('계산: 100/4','25')]:
            self.assertEqual(calculate(question),expected)
        for question in ['1/0','2**1000000','open("x")','2+','True']:
            self.assertIsNone(calculate(question))
        with patch.object(poster_chat,'chat',side_effect=AssertionError('model not needed')):
            self.assertEqual(poster_chat.answer_question('2+2',[]),'계산 결과: 4')

    def test_retrieval_context(self):
        lib.ingest('test.md',b'Photosynthesis converts light energy.')
        with patch.object(poster_chat,'chat',return_value='Answer [B1]') as model:
            answer=poster_chat.answer_question('Photosynthesis?',[],books_only=True)
            self.assertIn('test.md',answer)
            self.assertIn('converts light energy',str(model.call_args))
        with patch.object(poster_chat,'chat',side_effect=AssertionError('model not needed')):
            self.assertIn('찾지 못했습니다',poster_chat.answer_question('unrelatedxyz',[],books_only=True))

    def test_invalid_book(self):
        for filename,raw in [('x.exe',b'abc'),('x.txt',b''),('x.txt',b'\x00')]:
            with self.assertRaises(ValueError):lib.ingest(filename,raw)
        self.assertEqual(lib.catalog()['count'],0)

    def test_http(self):
        http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        host='127.0.0.1:'+str(http.server_port)
        th=threading.Thread(target=http.serve_forever,daemon=True)
        th.start()
        def req(path,body=None,headers=None):
            r=Request('http://'+host+path,data=body,headers={'Origin':'http://'+host,**(headers or {})})
            with urlopen(r,timeout=5) as response:return response.read()
        try:
            with patch.object(server,'HOST',host):
                self.assertIn(b'Poster AI',req('/'))
                self.assertFalse(json.loads(req('/library/import',b'gravity attracts mass',{'X-Book-Name':'science.txt'}))['duplicate'])
                books=json.loads(req('/library/list',b''))['books']
                self.assertEqual(len(books),1)
                self.assertEqual(json.loads(req('/chat',json.dumps({'question':'7*8','mode':'chat'}).encode()))['answer'],'계산 결과: 56')
                self.assertEqual(json.loads(req('/library/remove',json.dumps({'id':books[0]['id']}).encode()))['count'],0)
        finally:
            http.shutdown();http.server_close();th.join()

if __name__=='__main__':unittest.main()
