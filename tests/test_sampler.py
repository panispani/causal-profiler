import unittest
import random
import numpy as np
from constants import (
    QueryType,
    NoiseDistribution,
    NoiseMode,
    MechanismFamily,
    VariableDataType,
    FunctionSampling,
    VariableRole,
)
from space_of_interest import SpaceOfInterest
from sampler import Sampler
from query import Query
from variable import Variable
from scipy.stats import chisquare
from itertools import chain


class TestSampler(unittest.TestCase):

    def test_sample_discrete_function_with_sample_rejection(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        X0 = Variable(
            name="X0",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        U_X0 = Variable(
            name="U_X0",
            dimensionality=1,
            exogenous=True,
        )
        # 5 noise regions
        U_X0.noise_regions = [x / 10.0 for x in range(0, 10, 3)]  # 2^(2*3) = 2^6 = 32
        X1 = Variable(
            name="X1",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=3,
        )
        X2 = Variable(
            name="X2",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )

        mechanism = Sampler(
            SpaceOfInterest()
        ).sample_discrete_function_sample_rejection([U_X0, X1, X2], X0)

        assert mechanism == [
            (
                [
                    (0, 0, 0),
                    (0, 2, 0),
                    (0, 2, 1),
                    (1, 0, 0),
                    (1, 2, 1),
                    (2, 1, 0),
                    (2, 1, 1),
                    (2, 2, 1),
                    (3, 0, 0),
                    (3, 1, 0),
                    (3, 1, 1),
                    (4, 0, 0),
                    (4, 0, 1),
                    (4, 1, 0),
                    (4, 1, 1),
                    (4, 2, 1),
                ],
                1,
            ),
            (
                [
                    (0, 0, 1),
                    (0, 1, 0),
                    (0, 1, 1),
                    (1, 0, 1),
                    (1, 1, 0),
                    (1, 1, 1),
                    (1, 2, 0),
                    (2, 0, 0),
                    (2, 0, 1),
                    (2, 2, 0),
                    (3, 0, 1),
                    (3, 2, 0),
                    (3, 2, 1),
                    (4, 2, 0),
                ],
                0,
            ),
        ]

    def test_sample_discrete_function(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        X0 = Variable(
            name="X0",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        X1 = Variable(
            name="X1",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=3,
        )
        X2 = Variable(
            name="X2",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )

        mechanism = Sampler(SpaceOfInterest()).sample_discrete_function_random(
            [X1, X2], X0
        )

        assert mechanism == [
            ([(0, 0), (2, 0), (2, 1)], 1),
            ([(0, 1), (1, 0), (1, 1)], 0),
        ]

    def test_sample_discrete_function_enumerate(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        # Create variables
        input_var_1 = Variable(
            name="X1",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        input_var_2 = Variable(
            name="X2",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=3,
        )
        output_var = Variable(
            name="Y",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )

        # Create Sampler instance
        space_of_interest = SpaceOfInterest()
        sampler = Sampler(space_of_interest)

        # Generate the discrete function mechanism
        mechanism = sampler.sample_discrete_function_enumerate(
            input_vars=[input_var_1, input_var_2],
            output_var=output_var,
        )

        # Assert that the mechanism is not empty and is formatted correctly
        self.assertTrue(len(mechanism) > 0, "The mechanism should not be empty.")
        for entry in mechanism:
            self.assertIsInstance(entry, tuple, "Each entry should be a tuple.")
            self.assertEqual(len(entry), 2, "Each tuple should have 2 elements.")
            self.assertIsInstance(
                entry[0],
                list,
                "The first element should be a list of tuples (input configuration).",
            )
            for input_config in entry[0]:
                self.assertIsInstance(
                    input_config, tuple, "Each input configuration should be a tuple."
                )
            self.assertIsInstance(
                entry[1], int, "The second element should be an integer (output value)."
            )

        # Debug: Print the mechanism
        # print("Generated Mechanism:")
        # for entry in mechanism:
        # print(entry)

    def test_sampled_scm_no_exogenous_mechanisms(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        # Create a simple space of interest
        soi = SpaceOfInterest(
            number_of_nodes=(5, 5),  # fixed 5 nodes
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            expected_edges=1,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            markovian=True,
            semi_markovian=False,
            causal_graph=None,
            control_positivity=False,
            number_of_queries=2,
            query_type=QueryType.CONDITIONAL,
            number_of_data_points=100,
        )

        sampler = Sampler(soi, return_adjacency_matrix=False)
        scm = sampler.generate_scm()
        for var_id in scm.mechanisms:
            var = scm.variables[var_id]
            assert not var.exogenous

    def test_sampler_generate_samples_and_queries(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        # Create a simple space of interest
        soi = SpaceOfInterest(
            number_of_nodes=(5, 5),  # fixed 5 nodes
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            expected_edges=1,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            markovian=True,
            semi_markovian=False,
            causal_graph=None,
            control_positivity=False,
            number_of_queries=2,
            query_type=QueryType.CONDITIONAL,
            number_of_data_points=100,
        )

        sampler = Sampler(soi, return_adjacency_matrix=False)
        data, (queries, estimates), (graph, index_to_variable) = (
            sampler.generate_samples_and_queries()
        )

        # Check data shape
        self.assertEqual(len(data), 5)  # 5 variables
        for var_id, values in data.items():
            self.assertEqual(values.shape[0], 100)

        # Check queries
        self.assertEqual(len(queries), 2)
        self.assertEqual(len(estimates), 2)
        for q, e in zip(queries, estimates):
            print(f"Query: {q}, Estimate: {e}")
            self.assertTrue(isinstance(q, Query))
            self.assertTrue(isinstance(e, float) or isinstance(e, np.number))

        # Check graph
        self.assertIsInstance(graph, dict)
        # Keys should match variable IDs
        self.assertEqual(set(index_to_variable), set(data.keys()))

    def test_noise_regions_handling(self):
        soi = SpaceOfInterest(
            number_of_nodes=(3, 3),
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=(4, 5),
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V_to_PA",
            number_of_data_points=50,
        )

        sampler = Sampler(soi)
        scm = sampler._init_scm({"X1": ["X2"], "X2": ["X3"], "X3": []})  # Sample graph
        for var in scm.variables.values():
            if var.exogenous:
                self.assertIsNotNone(var.noise_regions)
                self.assertTrue(all(0 <= region <= 1 for region in var.noise_regions))

    def test_proportion_of_hidden_variables_in_data(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)
        total_variables = 20
        proportion_of_hidden_variables = 0.2
        soi = SpaceOfInterest(
            number_of_nodes=(total_variables, total_variables),
            variable_dimensionality=(1, 1),
            expected_edges="N",
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=(4, 5),
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V",
            number_of_data_points=50,
            proportion_of_hidden_variables=proportion_of_hidden_variables,
        )

        sampler = Sampler(soi)
        data, (queries, estimates), (graph, index_to_variable) = (
            sampler.generate_samples_and_queries()
        )

        number_of_variables = len(data.values())
        observed = [total_variables - number_of_variables, number_of_variables]
        # Use a chi2 test to check if it's approx (int cast) 20% less with p-value = 0.05
        # Expected
        expected = [
            total_variables * proportion_of_hidden_variables,
            total_variables * (1 - proportion_of_hidden_variables),
        ]

        chi2, p_value = chisquare(observed, f_exp=expected)
        print(f"Chi-squared statistic: {chi2}, P-value: {p_value}")
        assert p_value >= 0.05

    def test_proportion_of_hidden_variables_in_queries(self):
        soi = SpaceOfInterest(
            number_of_nodes=(15, 15),
            variable_dimensionality=(1, 1),
            expected_edges="N",
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=2,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V",
            number_of_data_points=50,
            proportion_of_hidden_variables=0.2,
            number_of_queries=10,
        )

        sampler = Sampler(soi)
        data, (queries, estimates), (graph, index_to_variable) = (
            sampler.generate_samples_and_queries()
        )

        for query in queries:
            all_variables = list(chain.from_iterable(query.vars.values()))
            assert all(
                var.visible for var in all_variables
            ), f"Not all variables are visible in {query}"

    def test_proportion_of_hidden_variables_in_graph(self):
        soi = SpaceOfInterest(
            number_of_nodes=(15, 15),
            variable_dimensionality=(1, 1),
            expected_edges="N",
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=(4, 5),
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V",
            number_of_data_points=50,
            proportion_of_hidden_variables=0.2,
        )

        sampler = Sampler(soi)
        data, (queries, estimates), (graph, index_to_variable) = (
            sampler.generate_samples_and_queries()
        )

        # Check the number of hidden variables in the graph and in the data is the same
        assert len(index_to_variable) == len(data.values())

    def test_noise_regions_evaluate_range(self):
        soi = SpaceOfInterest(
            number_of_nodes=(3, 3),
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=3,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions=(3, 10),  # Range of noise regions
            number_of_data_points=50,
        )

        sampler = Sampler(soi)
        scm = sampler._init_scm({"X1": ["X2"], "X2": ["X3"], "X3": []})  # Sample graph
        for var in scm.variables.values():
            if var.exogenous:
                self.assertIsNotNone(var.noise_regions)
                self.assertTrue(3 <= len(var.noise_regions) + 1 <= 10)

    def test_noise_regions_evaluate_expression(self):
        soi = SpaceOfInterest(
            number_of_nodes=(3, 3),
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=3,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V_to_PA / 2",  # Expression for noise regions
            number_of_data_points=50,
        )

        sampler = Sampler(soi)
        scm = sampler._init_scm({"X1": ["X2"], "X2": ["X3"], "X3": []})  # Sample graph

        self.assertEqual(len(scm.variables["U_X1"].noise_regions) + 1, 1)
        self.assertEqual(len(scm.variables["U_X2"].noise_regions) + 1, 13)
        self.assertEqual(len(scm.variables["U_X3"].noise_regions) + 1, 13)
        self.assertFalse(hasattr(scm.variables["X1"], "noise_regions"))
        self.assertFalse(hasattr(scm.variables["X2"], "noise_regions"))
        self.assertFalse(hasattr(scm.variables["X3"], "noise_regions"))

    def test_noise_region_evaluate_V_to_PA(self):
        soi = SpaceOfInterest(
            number_of_nodes=(3, 3),
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=3,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V_to_PA",
            number_of_data_points=50,
        )

        sampler = Sampler(soi)
        scm = sampler._init_scm({"X1": ["X2"], "X2": ["X3"], "X3": []})  # Sample graph

        self.assertEqual(len(scm.variables["U_X1"].noise_regions) + 1, 3)
        self.assertEqual(len(scm.variables["U_X2"].noise_regions) + 1, 27)
        self.assertEqual(len(scm.variables["U_X3"].noise_regions) + 1, 27)
        self.assertFalse(hasattr(scm.variables["X1"], "noise_regions"))
        self.assertFalse(hasattr(scm.variables["X2"], "noise_regions"))
        self.assertFalse(hasattr(scm.variables["X3"], "noise_regions"))

    def test_exogenous_variables_always_continuous(self):
        soi = SpaceOfInterest(
            number_of_nodes=(3, 3),
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            noise_mode=NoiseMode.ADDITIVE,
            noise_distribution=NoiseDistribution.UNIFORM,
            number_of_categories=3,
            noise_args=[-1, 1],
            variable_type=VariableDataType.DISCRETE,
            number_of_noise_regions="V_to_PA",
            number_of_data_points=50,
        )

        sampler = Sampler(soi)
        scm = sampler._init_scm({"X1": ["X2"], "X2": ["X3"], "X3": []})  # Sample graph

        self.assertEqual(
            scm.variables["U_X1"].variable_type, VariableDataType.CONTINUOUS
        )
        self.assertEqual(
            scm.variables["U_X2"].variable_type, VariableDataType.CONTINUOUS
        )
        self.assertEqual(
            scm.variables["U_X3"].variable_type, VariableDataType.CONTINUOUS
        )
        self.assertEqual(scm.variables["X1"].variable_type, VariableDataType.DISCRETE)
        self.assertEqual(scm.variables["X2"].variable_type, VariableDataType.DISCRETE)
        self.assertEqual(scm.variables["X3"].variable_type, VariableDataType.DISCRETE)

    def test_remove_interventions(self):
        # When sampling a type of query that requires interventions,
        # if one doesn't remove interventions the value of the variable will always stay the same
        # Practically speaking, this will make code fail because of failed braodcasting,
        # but here we explicitly check that all variables are un-intervened after sampling

        for query_type in [
            # QueryType.ATE,
            # QueryType.CATE,
            QueryType.CTF_TE,
        ]:
            random.seed(43)
            np.random.seed(43)

            soi = SpaceOfInterest(
                number_of_nodes=(3, 3),
                variable_dimensionality=(1, 1),
                mechanism_family=MechanismFamily.TABULAR,
                expected_edges=3,
                noise_mode=NoiseMode.ADDITIVE,
                noise_distribution=NoiseDistribution.UNIFORM,
                noise_args=[-1, 1],
                number_of_noise_regions="N",
                number_of_categories=2,
                variable_type=VariableDataType.DISCRETE,
                markovian=True,
                semi_markovian=False,
                causal_graph=None,
                control_positivity=False,
                number_of_queries=100,
                query_type=query_type,
                number_of_data_points=5,
            )

            sampler = Sampler(
                space_of_interest=soi, return_adjacency_matrix=False, n_samples=1000
            )
            scm = sampler.generate_scm()
            scm.sample_noise_variables()
            scm.compute_variables()
            (queries, estimates) = sampler._sample_and_evaluate_queries(scm)

            for var in scm.variables.values():
                self.assertNotEqual(var.variable_role, VariableRole.INTERVENED)

    def test_mechanism_N_r_max(self):
        # In function sampling methods like enumeration and sample rejection
        # the number of noise regions is bounded by N_r_max. This test, checks both
        # methods and whether the mechanisms are created correctly. The problem is that
        # the initially defined noise regions N are larger than N_r_max which means that
        # they have to be pruned

        for function_sampling in [
            FunctionSampling.ENUMERATE,
            FunctionSampling.RANDOM,
            FunctionSampling.SAMPLE_REJECTION,
        ]:
            random.seed(43)
            np.random.seed(43)

            soi = SpaceOfInterest(
                number_of_nodes=(3, 3),
                variable_dimensionality=(1, 1),
                mechanism_family=MechanismFamily.TABULAR,
                expected_edges=1,
                noise_mode=NoiseMode.ADDITIVE,
                noise_distribution=NoiseDistribution.UNIFORM,
                noise_args=[-1, 1],
                number_of_noise_regions="N",
                number_of_categories=2,
                variable_type=VariableDataType.DISCRETE,
                markovian=True,
                semi_markovian=False,
                causal_graph=None,
                control_positivity=False,
                number_of_queries=100,  # You need 100 to get duplicates
                query_type=QueryType.CONDITIONAL,
                number_of_data_points=5,
            )

            sampler = Sampler(
                space_of_interest=soi, return_adjacency_matrix=False, n_samples=1000
            )
            sampler.function_sampling = function_sampling

            # Not crashing means success
            sampler.generate_samples_and_queries()


if __name__ == "__main__":
    unittest.main()
