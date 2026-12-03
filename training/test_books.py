import tempfile
import unittest
from pathlib import Path
from book_corpus import read_books, split_books, token_blocks


class FakeTokenizer:
    eos_token_id = 0
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


class BookTests(unittest.TestCase):
    def test_dedup_split(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for i, ch in enumerate('abcd'):
                (p / f'{i}.txt').write_text(ch * 600, encoding='utf-8')
            (p / 'duplicate.md').write_text('a' * 600, encoding='utf-8')
            books = read_books(p)
            self.assertEqual(len(books), 4)
            train, valid = split_books(books)
            self.assertFalse({x[0] for x in train} & {x[0] for x in valid})
            self.assertEqual(len(train) + len(valid), 4)
    def test_full_next_token_labels(self):
        rows = token_blocks([('hash', 'abcdefghijk')], FakeTokenizer(), 5)
        self.assertEqual([v for r in rows for v in r['input_ids']], list(map(ord, 'abcdefghijk')) + [0])
        self.assertTrue(all(r['input_ids'] == r['labels'] for r in rows))
    def test_minimum_docs(self):
        with self.assertRaises(ValueError):
            split_books([('one','text')])


if __name__ == '__main__':
    unittest.main()
