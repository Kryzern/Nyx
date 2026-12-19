import sys as _sys, pathlib as _pl  # code lives in nyx/, benchmarks in bench/, tests in tests/
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("nyx", "bench", "tests") if str(_pl.Path(__file__).resolve().parents[1] / _d) not in _sys.path]
import random
import unittest

from mergebench import GlyphReader, challenges, move, render


class MergeTests(unittest.TestCase):
    def test_new_tile_cannot_merge_twice(self):
        board = (2, 0, 2, 4) + (0,)*12
        self.assertEqual(move(board, "left"), ((4, 4, 0, 0) + (0,)*12, 4))
        self.assertEqual(move(board, "right"), ((0, 0, 4, 4) + (0,)*12, 4))

    def test_stacked_pairs(self):
        board = (8, 0, 0, 0)*4
        self.assertEqual(move(board, "down"), ((0,)*8 + (16, 0, 0, 0)*2, 32))

    def test_balanced_and_readable(self):
        reader = GlyphReader()
        wins = 0
        for i, board in enumerate(challenges(20, random.Random(42))):
            horizontal, vertical = move(board, "left")[1], move(board, "up")[1]
            self.assertNotEqual(horizontal, vertical)
            wins += horizontal > vertical
            self.assertEqual(reader.read(render(board, i)), board)
        self.assertEqual(wins, 10)
