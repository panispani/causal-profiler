import unittest
from scm import SCM
from variable import Variable
from query import Query
from query_evaluator import QueryEvaluator
from sampler import Sampler
from space_of_interest import SpaceOfInterest
from constants import (
    MechanismFamily,
    NoiseDistribution,
    NoiseMode,
    NeuralNetworkType,
    VariableDataType,
)
import random
import numpy as np
import torch
from typing import List, Any, Dict, Callable


class TestQueryEvaluator(unittest.TestCase):
    def setUp(self):
        """
        Set up reusable SCMs, queries, and the QueryEvaluator for the tests.
        """
        self.query_evaluator = QueryEvaluator(n_samples=10000)
        # Seed for reproducibility
        SEED = 42
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def test_evaluate_CONDITIONAL_discrete_SCM(self):
        """
        Test conditional evaluation on a simple discrete SCM.
        """
        X = Variable(
            name="X", variable_type=VariableDataType.DISCRETE, noise_regions=[0.2]
        )
        Y = Variable(
            name="Y", variable_type=VariableDataType.DISCRETE, noise_regions=[0.1, 0.6]
        )
        scm = SCM(
            variables=[X, Y],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_mode=NoiseMode.ADDITIVE,
            noise_args=[0, 1],
        )
        scm.add_edges([(Y, X)])
        # Set mechanism for Y using a tabular function (includes U_Y)
        mechanism_args_y = [
            ([(0,), (2,)], 1),
            ([(1,)], 0),
        ]
        scm.set_function(Y, MechanismFamily.TABULAR, mechanism_args=mechanism_args_y)
        mechanism_args_x = [
            ([(0, 0), (1, 1)], 0),
            ([(1, 0), (0, 1)], 1),
        ]
        scm.set_function(X, MechanismFamily.TABULAR, mechanism_args=mechanism_args_x)

        # Create CONDITIONAL Query: P(Y=1 | X=0)
        query = Query.createL1Conditional(Y=Y, T=X, Y_value=1, T_value=0)

        # Evaluate query
        estimate = self.query_evaluator.evaluate_conditional(scm, query)
        self.assertIsNotNone(estimate, "Conditional estimate should not be None")
        print(f"Conditional Estimate: {estimate}")

    def test_evaluate_ATE_simple_SCM(self):
        """
        Test ATE evaluation on a simple continuous SCM.
        """
        # Create SCM
        X = Variable(name="X", variable_type=VariableDataType.CONTINUOUS)
        Y = Variable(name="Y", variable_type=VariableDataType.CONTINUOUS)
        Z = Variable(name="Z", variable_type=VariableDataType.CONTINUOUS)
        scm = SCM(
            variables=[X, Y, Z],
            noise_distribution=NoiseDistribution.GAUSSIAN,
            noise_mode=NoiseMode.FUNCTIONAL,
            noise_args=[0, 1],
        )
        scm.add_edges([(Z, X), (Z, Y), (X, Y)])
        for variable in [X, Y, Z]:
            scm.set_function(
                variable,
                MechanismFamily.LINEAR,
            )
        # Create ATE Query: E[Y | do(X=1)] - E[Y | do(X=0)]
        query = Query.createL2ATE(Y=Y, T=X, T1_value=1, T0_value=0)

        # Evaluate query
        estimate = self.query_evaluator.evaluate_ATE(scm, query)
        self.assertIsNotNone(estimate, "ATE estimate should not be None")
        print(f"ATE Estimate: {estimate}")

        sampler = Sampler(space_of_interest=SpaceOfInterest())
        estimate = sampler.evaluate_query(scm, query)
        print(f"Estimate: {estimate}")

    def test_evaluate_CATE_discrete_SCM(self):
        """
        Test CATE evaluation on a simple continuous SCM.
        """
        # Create SCM
        X = Variable(
            name="X", variable_type=VariableDataType.DISCRETE, noise_regions=[0.2]
        )
        Y = Variable(
            name="Y", variable_type=VariableDataType.DISCRETE, noise_regions=[0.1, 0.6]
        )
        Z = Variable(
            name="Z", variable_type=VariableDataType.DISCRETE, noise_regions=[0.5]
        )
        scm = SCM(
            variables=[X, Y, Z],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_mode=NoiseMode.ADDITIVE,
            noise_args=[0, 1],
        )
        scm.add_edges([(Z, X), (Z, Y), (X, Y)])
        # Set mechanism for X using a tabular function (includes U_X)
        mechanism_args_x = [
            ([(0, 0), (0, 1), (2, 0)], 1),
            ([(2, 1), (1, 0), (1, 1)], 0),
        ]
        scm.set_function(X, MechanismFamily.TABULAR, mechanism_args=mechanism_args_x)
        mechanism_args_y = [
            ([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 1), (1, 1, 1)], 0),
            (
                [
                    (2, 1, 1),
                    (0, 1, 0),
                    (1, 1, 0),
                    (2, 1, 0),
                    (0, 0, 1),
                    (1, 0, 1),
                    (2, 0, 1),
                ],
                1,
            ),
        ]
        scm.set_function(Y, MechanismFamily.TABULAR, mechanism_args=mechanism_args_y)
        mechanism_args_z = [
            ([(0,)], 0),
            ([(1,)], 1),
        ]
        scm.set_function(Z, MechanismFamily.TABULAR, mechanism_args=mechanism_args_z)

        # Create CATE Query:
        # Format: E[Y | do(T=1), X=x] - E[Y | do(T=0), X=x]
        # Here:   E[Y | do(X=1), Z=z] - E[Y | do(X=0), Z=z]
        query = Query.createL2CATE(Y=Y, T=X, T1_value=1, T0_value=0, X=Z, X_value=0)

        # Evaluate query
        estimate = self.query_evaluator.evaluate_CATE(scm, query)
        self.assertIsNotNone(estimate, "CATE estimate should not be None")
        print(f"CATE Estimate: {estimate}")


if __name__ == "__main__":
    unittest.main()
