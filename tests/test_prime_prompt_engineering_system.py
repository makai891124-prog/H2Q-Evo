import unittest

from h2q_project.services.prime_prompt_engineering_system import (
    MAX_ANALYSIS_VALUE,
    MAX_BASE36_LENGTH,
    MAX_ENCODE_LIMIT,
    PrimePromptEngineeringSystem,
)


class PrimePromptEngineeringSystemTests(unittest.TestCase):
    def setUp(self):
        self.system = PrimePromptEngineeringSystem()

    def test_prime_judgment(self):
        self.assertTrue(self.system.is_prime(2))
        self.assertTrue(self.system.is_prime(3))
        self.assertTrue(self.system.is_prime(29))
        self.assertFalse(self.system.is_prime(1))
        self.assertFalse(self.system.is_prime(0))
        self.assertFalse(self.system.is_prime(-7))
        self.assertFalse(self.system.is_prime(35))

    def test_structure_analysis_and_odd_step_factors(self):
        result = self.system.analyze_prime_structure([0, 1, 2, 4, 29, 360])
        structures = result["structures"]

        self.assertEqual(structures[0]["factors"], [])
        self.assertEqual(structures[1]["factors"], [])
        self.assertEqual(structures[2]["is_prime"], True)
        self.assertEqual(structures[3]["factors"], [2, 2])
        self.assertEqual(structures[4]["residue_mod_6"], 5)
        self.assertEqual(structures[4]["binary"], "11101")
        self.assertEqual(structures[5]["factors"], [2, 2, 2, 3, 3, 5])
        self.assertEqual(self.system.factors(999979 * 999983), [999979, 999983])
        self.assertEqual(self.system.factors(-12), [])

    def test_prime_encoding_roundtrip(self):
        encoded = self.system.encode_primes(50)
        decoded = self.system.decode_primes(encoded["delta_base36"])

        self.assertEqual(decoded, encoded["primes"])
        self.assertIn(47, decoded)
        self.assertEqual(self.system.encode_primes(1), {"primes": [], "delta_base36": ""})
        self.assertEqual(self.system.decode_primes(""), [])

    def test_negative_value_rejected_in_analyze(self):
        with self.assertRaises(ValueError):
            self.system.analyze_prime_structure([-3])

    def test_bool_and_non_int_rejected(self):
        for bad in (True, False, 3.5, "7", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    self.system.analyze_prime_structure([bad])
                with self.assertRaises(TypeError):
                    self.system.build_analysis_prompt(bad)
                with self.assertRaises(TypeError):
                    self.system.is_prime(bad)
                with self.assertRaises(TypeError):
                    self.system.factors(bad)
                with self.assertRaises(TypeError):
                    self.system.encode_primes(bad)
                with self.assertRaises(TypeError):
                    self.system.run_prime_coding_attempt(bad)

        with self.assertRaises(TypeError):
            self.system.analyze_prime_structure("23")

    def test_upper_bounds_enforced(self):
        with self.assertRaises(ValueError):
            self.system.analyze_prime_structure([MAX_ANALYSIS_VALUE + 1])
        with self.assertRaises(ValueError):
            self.system.build_analysis_prompt(MAX_ANALYSIS_VALUE + 1)
        with self.assertRaises(ValueError):
            self.system.build_analysis_prompt(-(MAX_ANALYSIS_VALUE + 1))
        with self.assertRaises(ValueError):
            self.system.is_prime(MAX_ANALYSIS_VALUE + 1)
        with self.assertRaises(ValueError):
            self.system.factors(MAX_ANALYSIS_VALUE + 1)
        with self.assertRaises(ValueError):
            self.system.encode_primes(MAX_ENCODE_LIMIT + 1)
        with self.assertRaises(ValueError):
            self.system.run_prime_coding_attempt(MAX_ENCODE_LIMIT + 1)

    def test_base36_strict_validation(self):
        for bad_encoded in ("-5.2", "A.b", "2..1", ".2", "2.", "2. 1", "2.1!", "z" * (MAX_BASE36_LENGTH + 1)):
            with self.subTest(bad_encoded=bad_encoded):
                with self.assertRaises(ValueError):
                    self.system.decode_primes(bad_encoded)

        with self.assertRaises(TypeError):
            self.system.decode_primes(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.system._from_base36("A")
        with self.assertRaises(ValueError):
            self.system._from_base36("-5")
        with self.assertRaises(ValueError):
            self.system._from_base36("1" * (MAX_BASE36_LENGTH + 1))
        with self.assertRaises(TypeError):
            self.system._from_base36(123)  # type: ignore[arg-type]
        self.assertEqual(self.system._from_base36("0"), 0)
        self.assertEqual(self.system._from_base36("1z"), 71)

    def test_run_prime_coding_attempt(self):
        result = self.system.run_prime_coding_attempt(10)
        self.assertIn("Target number: 10", result["prompt_example"])
        self.assertEqual(result["encoding"]["primes"], [2, 3, 5, 7])
        self.assertEqual(len(result["analysis"]["structures"]), 4)


if __name__ == "__main__":
    unittest.main()
