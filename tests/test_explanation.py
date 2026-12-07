"""Unit tests for src/explanation.py."""

import unittest

from src.explanation import (
    ATTRIBUTION_DISCLAIMER,
    build_explanation_bundle,
    extract_matched_urgency_keywords,
    generate_prediction_explanation,
    get_urgent_warning,
    is_urgent_prediction,
    normalize_priority,
)


FORBIDDEN_PHRASES = (
    "users affected",
    "affected users",
    "critical system",
    "production system",
    "business hours",
    "after hours",
    "report hour",
    "off-hours",
)


class ExplanationTests(unittest.TestCase):
    def test_urgent_with_keywords_and_warning(self) -> None:
        desc = "URGENT: Server outage and system crash blocking login."
        bundle = build_explanation_bundle(
            predicted_priority="Urgent",
            urgency_keyword_count=3,
            ticket_description=desc,
            ticket_type="Incident",
            support_queue="Service Outages and Maintenance",
        )
        self.assertTrue(bundle["is_urgent"])
        self.assertIsNotNone(bundle["urgent_warning"])
        self.assertEqual(bundle["matched_urgency_keywords"], ["urgent", "outage", "crash"])
        self.assertIn("Urgent", bundle["explanation"])
        self.assertIn("'urgent'", bundle["explanation"])
        self.assertIn("'outage'", bundle["explanation"])
        self.assertIn("'crash'", bundle["explanation"])
        self.assertIn("Incident", bundle["explanation"])
        self.assertIn("Service Outages and Maintenance", bundle["explanation"])
        self.assertIn(ATTRIBUTION_DISCLAIMER, bundle["explanation"])

    def test_urgent_without_keywords_does_not_claim_keywords_present(self) -> None:
        text = generate_prediction_explanation(
            predicted_priority="urgent",
            urgency_keyword_count=0,
            ticket_description="Cannot open my dashboard settings page today.",
            ticket_type="Incident",
            support_queue="Technical Support",
        )
        self.assertIn("No configured urgency keywords were matched", text)
        self.assertNotIn("contains 0 urgency-related indicator", text)
        self.assertTrue(is_urgent_prediction("urgent"))

    def test_high_and_normal_have_no_urgent_warning(self) -> None:
        high_text = generate_prediction_explanation(
            predicted_priority="High",
            urgency_keyword_count=0,
            ticket_description="Invoice discrepancy for March billing.",
            ticket_type="Request",
            support_queue="Billing and Payments",
        )
        normal_text = generate_prediction_explanation(
            predicted_priority="Normal",
            urgency_keyword_count=0,
            ticket_description="Question about password reset steps.",
            ticket_type="Request",
            support_queue="Customer Service",
        )
        self.assertIsNone(get_urgent_warning("High"))
        self.assertIsNone(get_urgent_warning("Normal"))
        self.assertIn("Billing and Payments", high_text)
        self.assertIn("reviewed soon", high_text)
        self.assertIn("Customer Service", normal_text)
        self.assertIn("regular Customer Service queue", normal_text)

    def test_missing_inputs_are_not_fabricated(self) -> None:
        text = generate_prediction_explanation(
            predicted_priority="Normal",
            urgency_keyword_count=None,
            ticket_description=None,
            ticket_type="",
            support_queue=None,
        )
        self.assertIn("Ticket type: not provided", text)
        self.assertIn("Support queue: not provided", text)
        self.assertIn("Ticket description: not provided", text)
        self.assertIn("regular support queue", text)

    def test_no_forbidden_hallucinated_claims(self) -> None:
        for priority in ("Urgent", "High", "Normal"):
            bundle = build_explanation_bundle(
                predicted_priority=priority,
                ticket_description="System failure and outage reported.",
                ticket_type="Incident",
                support_queue="IT Support",
            )
            combined = (
                bundle["explanation"] + " " + (bundle["urgent_warning"] or "")
            ).lower()
            for phrase in FORBIDDEN_PHRASES:
                self.assertNotIn(phrase, combined)

    def test_extract_matched_urgency_keywords_deduplicates_multiword(self) -> None:
        keywords = extract_matched_urgency_keywords(
            "Possible Security Breach! Another security   breach and urgent outage."
        )
        self.assertEqual(keywords, ["security breach", "urgent", "outage"])

    def test_invalid_priority_raises(self) -> None:
        with self.assertRaises(ValueError):
            normalize_priority("Critical")
        with self.assertRaises(ValueError):
            normalize_priority("")


if __name__ == "__main__":
    unittest.main()
