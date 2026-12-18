import json
import unittest
from checker import check


def verdicts(name):
    with open(f"cases/{name}.json", encoding="utf-8") as f:
        c = json.load(f)
    return [r["verdict"] for r in check(c["reference"], c["answer"])]


class Cases(unittest.TestCase):
    def test_supported(self):
        self.assertEqual(verdicts("supported"), ["SUPPORTED"])

    def test_unsupported(self):
        self.assertEqual(verdicts("unsupported"), ["UNSUPPORTED"])

    def test_in_between(self):  # one grounded claim, one invented claim
        self.assertEqual(verdicts("partial"), ["SUPPORTED", "UNSUPPORTED"])

    def test_contradicted(self):
        self.assertEqual(verdicts("contradicted"), ["CONTRADICTED", "CONTRADICTED"])

    def test_wrong_number_is_not_supported(self):
        r = check("Refunds take 5 business days.", "Refunds take 10 business days.")
        self.assertEqual(r[0]["verdict"], "CONTRADICTED")

    REF = ("Customers may return unused items within 30 days of delivery for a full refund. "
           "Refunds are issued to the original payment method within 5 business days.")

    def test_number_with_unknown_unit_is_partial(self):
        r = check(self.REF, "Refunds are issued to the original payment method within 24 hours.")
        self.assertEqual(r[0]["verdict"], "PARTIAL")
        self.assertTrue(r[0]["numbers"]["unmapped"])

    def test_number_with_same_unit_but_wrong_value_is_contradicted(self):
        r = check(self.REF, "Refunds are issued to the original payment method within 10 business days.")
        self.assertEqual(r[0]["verdict"], "CONTRADICTED")

    def test_claim_spanning_two_sentences_uses_a_window(self):
        r = check(self.REF, "Unused items returned within 30 days get a refund to the original payment method within 5 business days.")
        self.assertEqual(r[0]["verdict"], "SUPPORTED")

    def test_grounded_score(self):
        from checker import grounded_score
        self.assertEqual(grounded_score(check(self.REF, "You can return unused items within 30 days of delivery.")), 1.0)

    def test_compound_number_words(self):
        from checker import numbers
        self.assertEqual(numbers("open twenty four hours a day"), [(24.0, "hour")])

    def test_off_topic_answer_is_flagged(self):
        from checker import is_off_topic
        with open("cases/off_topic.json", encoding="utf-8") as f:
            c = json.load(f)
        self.assertTrue(is_off_topic(check(c["reference"], c["answer"])))

    def test_on_topic_answer_is_not_flagged(self):
        from checker import is_off_topic
        self.assertFalse(is_off_topic(check(self.REF, "You can return unused items within 30 days.")))

    def test_missing_required_facts(self):
        from checker import missing_facts
        with open("cases/missing_facts.json", encoding="utf-8") as f:
            c = json.load(f)
        m = missing_facts(c["answer"], c["required_facts"])
        self.assertEqual([x["status"] for x in m], ["MISSING"] * 3)

    def test_wrong_value_for_required_fact_is_flagged_wrong(self):
        from checker import missing_facts
        m = missing_facts("Refunds are issued within 10 business days.", ["Refunds are issued within 5 business days."])
        self.assertEqual(m[0]["status"], "WRONG")

    def test_labelled_accuracy_floor(self):
        """Regression guard, not a target: fails if the checker gets noticeably worse."""
        from evaluate import evaluate
        rows = evaluate()
        acc = sum(g == p for _, g, p in rows) / len(rows)
        self.assertGreaterEqual(acc, 0.70)


if __name__ == "__main__":
    unittest.main()
