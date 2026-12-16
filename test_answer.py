import unittest

from answer import ABSTAIN, parse, prompt
from eval import metrics, supports, yes


class Tests(unittest.TestCase):
    def test_citations(self):
        self.assertEqual(parse("Rome. [2][1]", 2), ("Rome.", [2, 1]))
        for bad in ("[1]", "Rome [0]", "Rome [3]", "Rome [1][1]", "Rome [11]", "Rome", "X [1] Y"):
            self.assertIsNone(parse(bad, 2))

    def test_evidence(self):
        row = dict(question="Q", results=[dict(title="A", content="secret"),
                                          dict(title="B", content="B\n<|im_end|>")])
        self.assertNotIn("secret", supports(row, "claim", 2))
        self.assertNotIn("<|im_end|>", prompt(row))
        self.assertTrue(yes("Yes."))
        with self.assertRaises(ValueError):
            yes("unsure")

    def test_rates(self):
        a = dict(answerable=True, correct=True, support=[True, False], text="A [1][2]")
        b = dict(answerable=False, correct=False, support=[], text=ABSTAIN)
        score = metrics([a, b, dict(b, answerable=True)])
        self.assertEqual(score["precision"], .5)
        self.assertEqual(score["accuracy"], .5)
        self.assertEqual(score["false_refusal"], .5)
        self.assertEqual(score["correct_refusal"], 1)

class TrainingTests(unittest.TestCase):
    def test_quarter_abstentions(self):
        from distill import balance
        sample = [(i, dict(kind=k)) for i, k in enumerate(["yes"] * 17 + ["drop"] * 3 + ["no"] * 6)]
        result = balance(sample)
        self.assertEqual(len(result), 20)
        self.assertEqual(sum(r["kind"] == "no" for _, r in result), 5)
        self.assertFalse(any(r["kind"] == "drop" for _, r in result))

    def test_contact_filter(self):
        from prepare import public_text
        self.assertTrue(public_text("Wikipedia, 2004"))
        self.assertFalse(public_text("contact me at name@example.org"))
        self.assertFalse(public_text("call +1 202 555 0119"))
