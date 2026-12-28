import csv
import io
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import request_replay as rr


class ReplayTest(unittest.TestCase):
    def test_timeline(self):
        rows = list(rr.replay(reversed(list(rr.workload()))))
        self.assertEqual([r[:3] + r[4:] for r in rows], [
            (0, 'arrive', 0, 1, 3, 1), (1, 'arrive', 1, 2, 4, 2),
            (2, 'arrive', 2, 3, 7, 2), (3, 'release', 0, 2, 6, 1),
            (3, 'release', 1, 1, 3, 0), (3, 'arrive', 3, 2, 6, 1),
            (5, 'release', 2, 1, 3, 1), (5, 'release', 3, 0, 0, 0)])

    def test_csv(self):
        def render(seed):
            with patch.object(sys, 'argv', ['replay', '--seed', seed, '--count', '64']), redirect_stdout(io.StringIO()) as out:
                rr.main()
                return out.getvalue()
        text = render('7')
        self.assertEqual(text, render('7'))
        self.assertNotEqual(text, render('8'))
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows), 128)
        active = {}
        for row in rows:
            key = row['rid']
            if row['event'] == 'arrive':
                self.assertNotIn(key, active)
                active[key] = row['blocks']
            else:
                self.assertEqual(active.pop(key), row['blocks'])
            self.assertEqual(int(row['active']), len(active))
            self.assertEqual(int(row['live_blocks']), len(set(' '.join(active.values()).split())))
        self.assertFalse(active)

    def test_invalid(self):
        req = next(rr.workload())
        for inputs in ([req, req], [req._replace(duration=0)], [req._replace(arrival=-1)], [req._replace(blocks=())]):
            with self.assertRaises(ValueError):
                list(rr.replay(inputs))


if __name__ == '__main__':
    unittest.main()
