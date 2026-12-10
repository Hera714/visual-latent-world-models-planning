import os
import unittest
from make_cases import make_cases

class CaseTests(unittest.TestCase):
    def test_disjoint_deterministic_and_bounds(self):
        lengths = [100] * 21
        groups, cases = make_cases(lengths)
        self.assertEqual((groups,cases), make_cases(lengths))
        self.assertEqual([len(cases[k]) for k in ('smoke','validation','formal')], [20,50,100])
        self.assertEqual(sum(map(len, groups.values())), len(set(sum(groups.values(), []))))
        for split, items in cases.items():
            self.assertEqual(len(items), len({(v['episode_id'],v['start_offset']) for v in items}))
            for v in items:
                self.assertIn(v['episode_id'], groups[split])
                self.assertLessEqual(v['start_offset']+v['goal_offset_steps'], lengths[v['episode_id']]-1)

    def test_insufficient_episodes(self):
        with self.assertRaises(ValueError): make_cases([100]*20)

if __name__ == '__main__': unittest.main()
