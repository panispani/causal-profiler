import unittest
import random
import numpy as np
from constants import (
    QueryType,
    NoiseDistribution,
    NoiseMode,
    MechanismFamily,
    VariableDataType,
    ErrorMetric,
)
from space_of_interest import SpaceOfInterest
from sampler import Sampler
from query import Query
from variable import Variable


class TestSampler(unittest.TestCase):

    def test_sample_discrete_function(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        X0 = Variable(
            name="X",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            noise_regions=[0.5],  # Binary
        )
        X1 = Variable(
            name="X",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            noise_regions=[0.2, 0.5],  # Ternary
        )
        X2 = Variable(
            name="X",
            dimensionality=1,
            variable_type=VariableDataType.DISCRETE,
            noise_regions=[0.6],  # Binary
        )

        mechanism = Sampler(SpaceOfInterest()).sample_discrete_function([X1, X2], X0)
        assert mechanism == [
            ([(0, 0), (2, 0), (2, 1)], 1),
            ([(0, 1), (1, 0), (1, 1)], 0),
        ]

    def test_sampler(self):
        # Fixed seed for reproducibility
        random.seed(42)
        np.random.seed(42)

        # Create a simple space of interest
        soi = SpaceOfInterest(
            number_of_nodes=(5, 5),  # fixed 5 nodes
            variable_dimensionality=(1, 1),
            mechanism_family=MechanismFamily.TABULAR,
            expected_degree=1,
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
        data, queries_and_estimates, (graph, index_to_variable) = (
            sampler.generate_samples_and_queries()
        )

        # Check data shape
        self.assertEqual(len(data), 5)  # 5 variables
        for var_id, values in data.items():
            self.assertEqual(values.shape[0], 100)

        # Check queries
        self.assertEqual(len(queries_and_estimates), 2)
        for q, e in queries_and_estimates:
            print(f"Query: {q}, Estimate: {e}")
            self.assertTrue(isinstance(q, Query))
            self.assertTrue(isinstance(e, float) or isinstance(e, np.number))

        # Check graph
        self.assertIsInstance(graph, dict)
        # Keys should match variable IDs
        self.assertEqual(set(index_to_variable), set(data.keys()))

    def test_evaluate_error(self):
        # We'll test the evaluate_error function on simple known values.
        predicted = [
            (Query(QueryType.CONDITIONAL, {}), 1.0),
            (Query(QueryType.CONDITIONAL, {}), 3.0),
        ]
        actual = [2.0, 2.0]

        # L1 error: mean(|pred - actual|) = mean(|[1-2, 3-2]|) = mean([1,1])=1
        error = self.sampler.evaluate_error(predicted, actual, ErrorMetric.L1)
        self.assertAlmostEqual(error, 1.0)

        # L2 error: sqrt(mean((pred-actual)^2)) = sqrt(( (1-2)^2+(3-2)^2 )/2) = sqrt((1+1)/2)=sqrt(1)=1
        error = self.sampler.evaluate_error(predicted, actual, ErrorMetric.L2)
        self.assertAlmostEqual(error, 1.0)

        # MSE: mean((pred-actual)^2) = (1+1)/2=1
        error = self.sampler.evaluate_error(predicted, actual, ErrorMetric.MSE)
        self.assertAlmostEqual(error, 1.0)

        # MAPE: mean(|(pred-actual)/actual|)*100 = ((|1-2|/2) + (|3-2|/2))/2 *100
        # = ((1/2)+(1/2))/2 *100 = (0.5+0.5)/2 *100= (1.0/2)*100=50
        error = self.sampler.evaluate_error(predicted, actual, ErrorMetric.MAPE)
        self.assertAlmostEqual(error, 50.0)

        # Hamming: fraction of positions that differ
        # predicted=[1.0,3.0], actual=[2.0,2.0], both differ, so hamming = 2/2=1
        error = self.sampler.evaluate_error(predicted, actual, ErrorMetric.HAMMING)
        self.assertAlmostEqual(error, 1.0)

        # Cosine distance:
        # pred=[1,3], actual=[2,2]
        # dot=1*2+3*2=2+6=8
        # norm(pred)=sqrt(1+9)=sqrt(10), norm(actual)=sqrt(4+4)=sqrt(8)
        # cos_sim=8/(sqrt(10)*sqrt(8)) = 8/(sqrt(80))=8/(8.944...)~0.8944
        # cos_distance=1-0.8944=0.1056 approx
        error = self.sampler.evaluate_error(predicted, actual, ErrorMetric.COSINE)
        self.assertAlmostEqual(error, 0.1056, places=4)

        # Also test when predicted is just [E1, E2]
        predicted_values = [1.0, 3.0]
        error = self.sampler.evaluate_error(predicted_values, actual, ErrorMetric.L1)
        self.assertAlmostEqual(error, 1.0)


if __name__ == "__main__":
    unittest.main()
