import unittest
import subprocess
import json
import os
from constants import (
    MechanismFamily,
    NoiseMode,
    NoiseDistribution,
    VariableDataType,
    QueryType,
    NeuralNetworkType,
)


class TestMain(unittest.TestCase):
    SCRIPT_PATH = "causal_profiler/main.py"  # Hack: path to the script

    def run_script(self, args):
        """Helper function to run the script with arguments and return parsed JSON output."""
        process = subprocess.run(
            ["python", self.SCRIPT_PATH] + args,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(process.stdout)

    def test_default_arguments(self):
        """Test running the script with no arguments (all defaults)."""
        result = self.run_script([])
        self.assertEqual(result["number_of_nodes"], [5, 15])
        self.assertEqual(result["variable_dimensionality"], [1, 1])
        self.assertEqual(result["mechanism_family"], MechanismFamily.TABULAR.value)
        self.assertEqual(
            result["mechanism_args"], [NeuralNetworkType.FEEDFORWARD.value, 4]
        )
        self.assertEqual(result["number_of_categories"], [2, 2])
        self.assertEqual(result["expected_edges"], "")
        self.assertEqual(result["noise_distribution"], NoiseDistribution.UNIFORM.value)
        self.assertEqual(result["noise_mode"], NoiseMode.ADDITIVE.value)
        self.assertEqual(result["noise_args"], [-1, 1])
        self.assertEqual(
            result["number_of_noise_regions"], None
        )  # because it's continuous
        self.assertEqual(result["variable_type"], VariableDataType.CONTINUOUS.value)
        self.assertFalse(result["markovian"])
        self.assertFalse(result["semi_markovian"])
        self.assertEqual(result["proportion_of_hidden_variables"], 0.0)
        self.assertIsNone(result["causal_graph"])
        self.assertFalse(result["control_positivity"])
        self.assertEqual(result["number_of_queries"], 1)
        self.assertEqual(result["query_type"], QueryType.CTF_TE.value)
        self.assertIsNone(result["specific_query"])
        self.assertEqual(result["number_of_data_points"], 1000)

    def test_valid_custom_arguments(self):
        """Test running the script with valid custom arguments."""
        result = self.run_script(
            [
                "--number_of_nodes",
                "10",
                "20",
                "--variable_dimensionality",
                "3",
                "5",
                "--mechanism_family",
                "NEURAL_NETWORK",
                "--mechanism_args",
                "RNN,8",
                "--expected_edges",
                "log(N)",
                "--noise_distribution",
                "GAUSSIAN",
                "--number_of_categories",
                "4",
                "--noise_mode",
                "MULTIPLICATIVE",
                "--noise_args",
                "0,1",
                "--number_of_noise_regions",
                "V_to_PA/2",
                "--variable_type",
                "DISCRETE",
                "--markovian",
                "--proportion_of_hidden_variables",
                "0.14",
                "--control_positivity",
                "--causal_graph",
                "graph_file.txt",
                "--number_of_queries",
                "2",
                "--query_type",
                "CATE",
                "--specific_query",
                "example_query",
                "--number_of_data_points",
                "500",
            ]
        )

        self.assertEqual(result["number_of_nodes"], [10, 20])
        self.assertEqual(result["variable_dimensionality"], [3, 5])
        self.assertEqual(
            result["mechanism_family"], MechanismFamily.NEURAL_NETWORK.value
        )
        self.assertEqual(result["mechanism_args"], [NeuralNetworkType.RNN.value, 8])
        self.assertEqual(result["expected_edges"], "log(N)")
        self.assertEqual(result["number_of_categories"], [4, 4])
        self.assertEqual(result["noise_distribution"], NoiseDistribution.GAUSSIAN.value)
        self.assertEqual(result["noise_mode"], NoiseMode.MULTIPLICATIVE.value)
        self.assertEqual(result["noise_args"], [0, 1])
        self.assertEqual(result["number_of_noise_regions"], "V_to_PA/2")
        self.assertEqual(result["variable_type"], VariableDataType.DISCRETE.value)
        self.assertTrue(result["markovian"])
        self.assertFalse(result["semi_markovian"])
        self.assertEqual(result["proportion_of_hidden_variables"], 0.14)
        self.assertEqual(result["causal_graph"], "graph_file.txt")
        self.assertTrue(result["control_positivity"])
        self.assertEqual(result["number_of_queries"], 2)
        self.assertEqual(result["query_type"], QueryType.CATE.value)
        self.assertEqual(result["specific_query"], "example_query")
        self.assertEqual(result["number_of_data_points"], 500)

    def test_invalid_mechanism_family(self):
        """Test running the script with an invalid mechanism_family argument."""
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script(["--mechanism_family", "unsupported"])

    def test_invalid_noise_distribution(self):
        """Test running the script with an invalid noise_distribution argument."""
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script(["--noise_distribution", "unsupported"])

    def test_invalid_noise_mode(self):
        """Test running the script with an invalid noise_mode argument."""
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script(["--noise_mode", "unsupported"])

    def test_invalid_query_type(self):
        """Test running the script with an invalid query_type argument."""
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script(["--query_type", "invalid_query"])

    # TODO: Unimplemented
    # def test_case_insensitivity(self):
    #     """Test that mechanism_family, noise_distribution, variable_type, and query_type are case-insensitive."""
    #     result = self.run_script(
    #         [
    #             "--mechanism_family",
    #             "NN",
    #             "--noise_distribution",
    #             "Gaussian",
    #             "--variable_type",
    #             "DISCRETE",
    #             "--query_type",
    #             "ate",
    #         ]
    #     )
    #     self.assertEqual(result["mechanism_family"], "nn")
    #     self.assertEqual(result["noise_distribution"], "gaussian")
    #     self.assertEqual(result["variable_type"], "discrete")
    #     self.assertEqual(result["query_type"], "ate")

    def test_minimum_required_number_of_nodes(self):
        """Test that number_of_nodes enforces minimum size >= 1."""
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script(["--number_of_nodes", "(0, 10)"])

    def test_nonexistent_file_for_causal_graph(self):
        """Test that a non-existent file path for causal_graph raises no error as it's only a string."""
        result = self.run_script(["--causal_graph", "nonexistent_file.txt"])
        self.assertEqual(result["causal_graph"], "nonexistent_file.txt")

    def test_invalid_number_of_data_points(self):
        """Test running the script with an invalid number_of_data_points argument."""
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script(["--number_of_data_points", "-1"])

    def test_mechanism_args_with_values(self):
        """Test mechanism_args with specified values."""
        result = self.run_script(["--mechanism_args", "FF,4"])
        self.assertEqual(
            result["mechanism_args"], [NeuralNetworkType.FEEDFORWARD.value, 4]
        )


if __name__ == "__main__":
    unittest.main()
