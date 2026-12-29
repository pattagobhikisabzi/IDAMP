from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from consistency import (
    Normalizer,
    Canonicalizer,
    EntityMatcher,
    ReviewQueue,
    ConsistencyEngine,
)


class TestNormalizer(unittest.TestCase):
    def setUp(self):
        self.normalizer = Normalizer(casing="title")

    def test_whitespace_and_unicode(self):
        df = pd.DataFrame({"col": ["  apple  ", "samsung\t electronics  ", "apple\n"]})
        result, audit = self.normalizer.transform(df)
        self.assertEqual(result["col"].tolist(), ["Apple", "Samsung Electronics", "Apple"])
        self.assertFalse(audit.empty)

    def test_missing_markers(self):
        df = pd.DataFrame({"status": ["N/A", "active", "-", "none", "unknown", "valid"]})
        result, _ = self.normalizer.transform(df)
        self.assertTrue(pd.isna(result["status"].iloc[0]))
        self.assertEqual(result["status"].iloc[1], "Active")
        self.assertTrue(pd.isna(result["status"].iloc[2]))
        self.assertTrue(pd.isna(result["status"].iloc[3]))
        self.assertTrue(pd.isna(result["status"].iloc[4]))
        self.assertEqual(result["status"].iloc[5], "Valid")

    def test_boolean_normalization(self):
        df = pd.DataFrame({"flag": ["yes", "no", "YES", "No", "y", "n"]})
        result, _ = self.normalizer.transform(df, column_roles={"flag": "boolean"})
        self.assertEqual(result["flag"].tolist(), [True, False, True, False, True, False])


class TestCanonicalizer(unittest.TestCase):
    def setUp(self):
        # 100% generic: user-provided rules only
        self.canonicalizer = Canonicalizer(
            mappings={
                "department": {
                    "eng": "Engineering",
                    "engineering dept": "Engineering",
                    "hr": "Human Resources",
                }
            }
        )

    def test_custom_mappings(self):
        df = pd.DataFrame({"department": ["eng", "Engineering Dept", "HR", "Marketing"]})
        result, audit = self.canonicalizer.transform(df)
        self.assertEqual(
            result["department"].tolist(),
            ["Engineering", "Engineering", "Human Resources", "Marketing"],
        )
        self.assertEqual(len(audit), 3)


class TestEntityMatcher(unittest.TestCase):
    def setUp(self):
        self.matcher = EntityMatcher(
            match_threshold=0.85,
            review_threshold=0.72,
            use_embeddings=False,
        )

    def test_token_containment_and_exact(self):
        refs = ["Cardiology Clinic", "Pediatrics Unit", "Neurology Lab"]
        values = ["Cardiology Clinic", "Cardiology", "Pediatrics", "Orthopedics"]
        matches = self.matcher.match_against_references(values, refs)
        match_dict = {m["original_value"]: m for m in matches}

        self.assertEqual(match_dict["Cardiology Clinic"]["status"], "exact_match")
        self.assertEqual(match_dict["Cardiology"]["status"], "auto_match")
        self.assertEqual(match_dict["Cardiology"]["candidate"], "Cardiology Clinic")
        self.assertEqual(match_dict["Pediatrics"]["status"], "auto_match")
        self.assertEqual(match_dict["Pediatrics"]["candidate"], "Pediatrics Unit")


class TestReviewQueue(unittest.TestCase):
    def setUp(self):
        self.queue = ReviewQueue()

    def test_add_and_resolve(self):
        records = [{
            "column": "sensor_type",
            "original_value": "temp_celsius",
            "candidate_value": "Temperature",
            "confidence": 0.80,
            "margin": 0.08,
            "occurrences": 12,
            "reason": "ambiguous_match",
        }]
        self.queue.add(records)
        pending = self.queue.get_pending()
        self.assertEqual(len(pending), 1)

        resolved = self.queue.resolve(review_id=pending.iloc[0]["review_id"], decision="approve")
        self.assertEqual(resolved["status"], "approved")
        self.assertEqual(resolved["approved_value"], "Temperature")

        # Export canonical rules
        rules = self.queue.export_canonical_rules()
        self.assertEqual(rules["sensor_type"]["temp_celsius"], "Temperature")


class TestConsistencyEngineGeneralized(unittest.TestCase):
    def setUp(self):
        self.engine = ConsistencyEngine()

    def test_target_variable_strictly_unmodified(self):
        """
        CRITICAL TEST: Target variable must NEVER be modified, canonicalized,
        or imputed, regardless of the column names or domain.
        """
        raw_data = {
            "category": ["electronics", "ELECTRONICS", "Mobile", "mobile"],
            # Target variable with noisy values that must NOT be altered
            "target_salary": ["$120,000", "  95000  ", "N/A", "$120,000"],
            "target_class": ["retained", "RETAINED", "churn", "churn"],
        }
        df = pd.DataFrame(raw_data)
        original_copy = df.copy(deep=True)

        results = self.engine.run(
            df,
            target_column=["target_salary", "target_class"],
        )

        processed = results["processed_data"]

        # Feature column cleaned
        self.assertEqual(processed["category"].tolist(), ["Electronics", "Electronics", "Mobile", "Mobile"])

        # Target columns MUST be 100% bit-for-bit identical to original
        self.assertTrue(processed["target_salary"].equals(original_copy["target_salary"]))
        self.assertTrue(processed["target_class"].equals(original_copy["target_class"]))

        # Verify target protection was audited
        target_audit = results["target_audit"]
        self.assertFalse(target_audit.empty)
        self.assertEqual(sorted(target_audit["column"].tolist()), ["target_class", "target_salary"])
        self.assertTrue((target_audit["normalized_value"] == "UNTOUCHED").all())

    def test_domain_agnostic_healthcare_dataset(self):
        """
        Verify that the Consistency Engine is 100% domain-agnostic and works
        on a Clinical/Healthcare dataset with arbitrary column names.
        """
        clinical_data = {
            "patient_code": ["P_001", "P_002", "P_003", "P_004"],
            "diagnosis_label": [
                "Type 2 Diabetes", "type 2 diabetes", "Type 2 Diabtes", "Asthma"
            ],
            "bp_stage": ["NORMAL", "normal", "Hypertensive", "hypertensive"],
            "smoker_status": ["yes", "no", "YES", "no"],
            # Target variable (readmission risk)
            "target_readmitted_30d": ["YES", "NO", "YES", "NO"],
        }
        df = pd.DataFrame(clinical_data)
        original_copy = df.copy(deep=True)

        results = self.engine.run(
            df,
            target_column="target_readmitted_30d",
        )

        processed = results["processed_data"]

        # Target column MUST be completely untouched
        self.assertTrue(processed["target_readmitted_30d"].equals(original_copy["target_readmitted_30d"]))

        # Boolean feature column standardized
        self.assertEqual(processed["smoker_status"].tolist(), [True, False, True, False])

        # Casing on bp_stage unified to Title Case
        self.assertEqual(processed["bp_stage"].tolist(), ["Normal", "Normal", "Hypertensive", "Hypertensive"])

        # Typos in diagnosis_label unified
        self.assertEqual(processed["diagnosis_label"].iloc[0], "Type 2 Diabetes")
        self.assertEqual(processed["diagnosis_label"].iloc[1], "Type 2 Diabetes")


if __name__ == "__main__":
    unittest.main()
