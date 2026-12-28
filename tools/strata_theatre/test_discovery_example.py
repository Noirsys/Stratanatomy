"""Check the public example against the same grouped split and UI score."""
import json
from pathlib import Path
import unittest

from discovery_moment_web import push_view
from discovery_proof import proof_comparison


class PublicExample(unittest.TestCase):
    def test_matched_arms(self):
        data = json.loads((Path(__file__).resolve().parents[2] / 'examples/language.json').read_text(encoding='utf-8'))
        c = proof_comparison('language')
        expected = {x.group: x.text for x, test in zip(c.examples, c.held_out) if test and x.label == -1}
        runs = data['heldOut']['runs']
        self.assertEqual(len(expected), 48)
        self.assertEqual([r['source'] for r in runs], ['baseline', 'learned', 'random'])
        for r in runs:
            self.assertEqual([x['group'] for x in r['replies']], list(expected))
            self.assertEqual([x['prompt'] for x in r['replies']], list(expected.values()))
            self.assertEqual((r['layer'], r['scope']), (16, 'all-positions'))
        self.assertEqual([r['multiple'] for r in runs], [0, 2, 2])
        self.assertTrue(all(x['group'] not in expected for r in data['training']['runs'] for x in r['replies']))
        card, = push_view(dict(data['heldOut'], target='French'))
        self.assertEqual([sum(x['answerLanguage'] == 'French' and not x['broken'] for x in card[k])
                          for k in ('noPush', 'pushed', 'random')], [0, 47, 0])
        self.assertEqual(card['stamp'], 'real')
