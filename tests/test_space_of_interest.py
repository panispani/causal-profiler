import unittest
import json
import os
from space_of_interest import (
    SpaceOfInterest,
)


class TestSpaceOfInterest(unittest.TestCase):

    def test_default_initialization(self):
        space = SpaceOfInterest()
        self.assertEqual(space.number_of_nodes, (5, 15))
        self.assertEqual(space.variable_dimensionality, 1)
        self.assertEqual(space.function_family, "linear")
        self.assertEqual(space.mechanism_args, [])
        self.assertEqual(space.expected_degree, "")
        self.assertEqual(space.noise_distribution, "uniform")
        self.assertEqual(space.noise_mode, "additive")
        self.assertEqual(space.noise_args, [-1, 1])
        self.assertEqual(space.variable_type, "continuous")
        self.assertTrue(space.markovian)
        self.assertFalse(space.semi_markovian)
        self.assertIsNone(space.causal_graph)
        self.assertFalse(space.control_positivity)
        self.assertEqual(space.number_of_queries, 1)
        self.assertEqual(space.query_type, "conditional")
        self.assertIsNone(space.specific_query)
        self.assertEqual(space.number_of_data_points, 100)

    def test_number_of_nodes_range(self):
        space = SpaceOfInterest(number_of_nodes=(10, 20))
        self.assertEqual(space.number_of_nodes, (10, 20))

        # Invalid range
        with self.assertRaises(AssertionError):
            SpaceOfInterest(number_of_nodes=(0, 10))

        with self.assertRaises(AssertionError):
            SpaceOfInterest(number_of_nodes=(-1, -5))

    def test_variable_dimensionality(self):
        space = SpaceOfInterest(variable_dimensionality=5)
        self.assertEqual(space.variable_dimensionality, 5)

        with self.assertRaises(AssertionError):
            SpaceOfInterest(variable_dimensionality=0)

    def test_function_family(self):
        for function_family in ["nn", "linear", "tabular"]:
            space = SpaceOfInterest(function_family=function_family)
            self.assertEqual(space.function_family, function_family)

        with self.assertRaises(AssertionError):
            SpaceOfInterest(function_family="unsupported")

    def test_mechanism_args(self):
        space = SpaceOfInterest(mechanism_args=["FF", 4])
        self.assertEqual(space.mechanism_args, ["FF", 4])

        with self.assertRaises(AssertionError):
            SpaceOfInterest(mechanism_args="not_a_list")

    def test_noise_distribution(self):
        for noise_distribution in ["uniform", "gaussian", "gaussian-mixture"]:
            space = SpaceOfInterest(noise_distribution=noise_distribution)
            self.assertEqual(space.noise_distribution, noise_distribution)

        with self.assertRaises(AssertionError):
            SpaceOfInterest(noise_distribution="invalid_noise_distribution")

    def test_noise_mode(self):
        for noise_mode in ["additive", "multiplicative", "functional"]:
            space = SpaceOfInterest(noise_mode=noise_mode)
            self.assertEqual(space.noise_mode, noise_mode)

        with self.assertRaises(AssertionError):
            SpaceOfInterest(noise_mode="invalid_noise_mode")

    def test_noise_args(self):
        space = SpaceOfInterest(noise_args=[0, 1])
        self.assertEqual(space.noise_args, [0, 1])

        with self.assertRaises(AssertionError):
            SpaceOfInterest(noise_args=[1])

    def test_markovian_and_semi_markovian(self):
        # Test that both cannot be true at the same time
        with self.assertRaises(AssertionError):
            SpaceOfInterest(markovian=True, semi_markovian=True)

    def test_query_type(self):
        for query_type in [
            "conditional",
            "CATE",
            "ATE",
            "ITE",
            "Ctf-DE",
            "Ctf-IE",
            "Ctf-SE",
        ]:
            space = SpaceOfInterest(query_type=query_type)
            self.assertEqual(space.query_type, query_type)

        with self.assertRaises(AssertionError):
            SpaceOfInterest(query_type="invalid_query")

    def test_specific_query(self):
        space = SpaceOfInterest(specific_query="query_string")
        self.assertEqual(space.specific_query, "query_string")

        space = SpaceOfInterest(specific_query=None)
        self.assertIsNone(space.specific_query)

    def test_number_of_data_points(self):
        space = SpaceOfInterest(number_of_data_points=10)
        self.assertEqual(space.number_of_data_points, 10)

        with self.assertRaises(AssertionError):
            SpaceOfInterest(number_of_data_points=0)

    def test_file_save_and_load(self):
        filename = "test_space_config.json"
        space = SpaceOfInterest(
            number_of_nodes=(8, 12),
            variable_dimensionality=2,
            function_family="nn",
            mechanism_args=["RNN", 8],
            expected_degree="log(N)",
            noise_distribution="gaussian",
            noise_mode="multiplicative",
            noise_args=[0, 1],
            variable_type="discrete",
            markovian=False,
            semi_markovian=True,
            causal_graph="graph_file.txt",
            control_positivity=True,
            number_of_queries=3,
            query_type="ATE",
            specific_query="query_example",
            number_of_data_points=500,
        )

        space.save_to_file(filename)
        loaded_space = SpaceOfInterest.load_from_file(filename)

        # Check all attributes match
        self.assertEqual(loaded_space.number_of_nodes, (8, 12))
        self.assertEqual(loaded_space.variable_dimensionality, 2)
        self.assertEqual(loaded_space.function_family, "nn")
        self.assertEqual(loaded_space.mechanism_args, ["RNN", 8])
        self.assertEqual(loaded_space.expected_degree, "log(N)")
        self.assertEqual(loaded_space.noise_distribution, "gaussian")
        self.assertEqual(loaded_space.noise_mode, "multiplicative")
        self.assertEqual(loaded_space.noise_args, [0, 1])
        self.assertEqual(loaded_space.variable_type, "discrete")
        self.assertFalse(loaded_space.markovian)
        self.assertTrue(loaded_space.semi_markovian)
        self.assertEqual(loaded_space.causal_graph, "graph_file.txt")
        self.assertTrue(loaded_space.control_positivity)
        self.assertEqual(loaded_space.number_of_queries, 3)
        self.assertEqual(loaded_space.query_type, "ATE")
        self.assertEqual(loaded_space.specific_query, "query_example")
        self.assertEqual(loaded_space.number_of_data_points, 500)

        # Clean up
        os.remove(filename)

    def test_invalid_filename(self):
        with self.assertRaises(FileNotFoundError):
            SpaceOfInterest.load_from_file("non_existent_file.json")


if __name__ == "__main__":
    unittest.main()
