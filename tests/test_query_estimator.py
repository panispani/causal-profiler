import unittest
from scm import SCM
from variable import Variable
from query import Query
from query_estimator import QueryEstimator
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


class TestQueryEstimator(unittest.TestCase):
    def setUp(self):
        """
        Set up reusable SCMs, queries, and the QueryEvaluator for the tests.
        """
        self.query_estimator = QueryEstimator(n_samples=10000)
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
            name="X",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        Y = Variable(
            name="Y",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=3,
        )
        scm = SCM(
            variables=[X, Y],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[0, 1],
        )
        # Manually set noise regions of exogenous variables
        [U_X_name] = scm.parents[X.name]
        scm.variables[U_X_name].noise_regions = [0.2]
        [U_Y_name] = scm.parents[Y.name]
        scm.variables[U_Y_name].noise_regions = [0.1, 0.6]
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
        query = Query.createL1Conditional(Y=Y, X=X, Y_value=1, X_value=0)

        # Evaluate query
        estimate = self.query_estimator.evaluate_conditional(scm, query)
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
        estimate = self.query_estimator.evaluate_ATE(scm, query)
        self.assertIsNotNone(estimate, "ATE estimate should not be None")
        print(f"ATE Estimate: {estimate}")

        estimate = self.query_estimator.evaluate_query(scm, query)
        print(f"Estimate: {estimate}")

    # For now: CATE doesn't support continuous variables
    # def test_evaluate_CATE_continuous_SCM(self):
    #     """
    #     Test CATE evaluation on a simple continuous SCM.
    #     """
    #     # Create SCM
    #     X = Variable(name="X", variable_type=VariableDataType.CONTINUOUS)
    #     Y = Variable(name="Y", variable_type=VariableDataType.CONTINUOUS)
    #     Z = Variable(name="Z", variable_type=VariableDataType.CONTINUOUS)
    #     scm = SCM(
    #         variables=[X, Y, Z],
    #         noise_distribution=NoiseDistribution.GAUSSIAN,
    #         noise_mode=NoiseMode.FUNCTIONAL,
    #         noise_args=[0, 1],
    #     )
    #     scm.add_edges([(Z, X), (Z, Y), (X, Y)])
    #     for variable in [X, Y, Z]:
    #         scm.set_function(variable, MechanismFamily.LINEAR)

    #     # Create CATE Query:
    #     # Format: E[Y | do(T=1), X=x] - E[Y | do(T=0), X=x]
    #     # Here:   E[Y | do(X=1), Z=z] - E[Y | do(X=0), Z=z]
    #     query = Query.createL2CATE(Y=Y, T=X, T1_value=1, T0_value=0, X=Z, X_value=0)

    #     # Evaluate query
    #     estimate = self.query_estimator.evaluate_CATE(scm, query)
    #     self.assertIsNotNone(estimate, "CATE estimate should not be None")
    #     print(f"CATE Estimate: {estimate}")

    def test_evaluate_CATE_discrete_SCM(self):
        """
        Test CATE evaluation on a simple continuous SCM.
        """
        # Create SCM
        X = Variable(
            name="X",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        Y = Variable(
            name="Y",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=3,
        )
        Z = Variable(
            name="Z",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        scm = SCM(
            variables=[X, Y, Z],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[0, 1],
        )
        # Manually set noise regions of exogenous variables
        [U_X_name] = scm.parents[X.name]
        scm.variables[U_X_name].noise_regions = [0.2]
        [U_Y_name] = scm.parents[Y.name]
        scm.variables[U_Y_name].noise_regions = [0.1, 0.6]
        [U_Z_name] = scm.parents[Z.name]
        scm.variables[U_Z_name].noise_regions = [0.5]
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
        estimate = self.query_estimator.evaluate_CATE(scm, query)
        self.assertIsNotNone(estimate, "CATE estimate should not be None")
        print(f"CATE Estimate: {estimate}")

    def test_evaluate_CTF_TE_discrete_SCM(self):
        """
        Test CTF-TE evaluation on a simple discrete SCM.
        """
        # Create variables
        T = Variable(
            name="T",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        Y = Variable(
            name="Y",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        X1 = Variable(
            name="X1",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        X2 = Variable(
            name="X2",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )

        # Create SCM
        scm = SCM(
            variables=[T, Y, X1, X2],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[0, 1],
        )
        # Manually set noise regions of exogenous variables
        [U_T_name] = scm.parents[T.name]
        scm.variables[U_T_name].noise_regions = [0.5]
        [U_Y_name] = scm.parents[Y.name]
        scm.variables[U_Y_name].noise_regions = [0.4]
        [U_X1_name] = scm.parents[X1.name]
        scm.variables[U_X1_name].noise_regions = [0.6]
        [U_X2_name] = scm.parents[X2.name]
        scm.variables[U_X2_name].noise_regions = [0.5]
        scm.add_edges([(X1, T), (X2, T), (T, Y), (X1, Y), (X2, Y)])

        # Set mechanisms
        def sum_mod_2(parents: List[Variable]):  # [U_T, X1, X2]
            return sum([parent.value for parent in parents]) % 2  # binary outcome

        scm.set_function(T, MechanismFamily.CUSTOM, custom_function=sum_mod_2)
        scm.set_function(Y, MechanismFamily.CUSTOM, custom_function=sum_mod_2)
        scm.set_function(
            X1, MechanismFamily.CUSTOM, custom_function=lambda x: x[0].value
        )
        scm.set_function(
            X2, MechanismFamily.CUSTOM, custom_function=lambda x: x[0].value
        )

        # Create Ctf-TE Query: P(Y_{do(T=1)} | X1=1, X2=0) - P(Y_{do(T=0)} | X1=1, X2=0)
        query = Query.createL3CtfTE(
            Y=Y,
            T=T,
            V_F=[X1, X2],
            T1_value=1,
            T0_value=0,
            V_F_value=[1, 0],
            Y_value=1,  # Target Y value
        )

        # Evaluate query
        estimate = self.query_estimator.evaluate_query(scm, query)
        self.assertIsNotNone(estimate, "CTF-TE estimate should not be None")
        print(f"CTF-TE Estimate: {estimate}")

    def test_evaluate_INTERVENTIONAL_PROB_discrete_SCM(self):
        """
        Test interventional probability evaluation on a simple discrete SCM.
        """
        # Create SCM
        X = Variable(
            name="X",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        Y = Variable(
            name="Y",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=3,
        )
        Z = Variable(
            name="Z",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        scm = SCM(
            variables=[X, Y, Z],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[0, 1],
        )
        # Manually set noise regions of exogenous variables
        [U_X_name] = scm.parents[X.name]
        scm.variables[U_X_name].noise_regions = [0.2]
        [U_Y_name] = scm.parents[Y.name]
        scm.variables[U_Y_name].noise_regions = [0.1, 0.6]
        [U_Z_name] = scm.parents[Z.name]
        scm.variables[U_Z_name].noise_regions = [0.5]
        scm.add_edges([(Z, X), (Z, Y), (X, Y)])
        # Set mechanism for X using a tabular function (includes U_X) - never used because of do
        mechanism_args_x = [
            ([(0, 0), (0, 1)], 1),
            ([(1, 0), (1, 1)], 0),
        ]
        scm.set_function(X, MechanismFamily.TABULAR, mechanism_args=mechanism_args_x)
        mechanism_args_y = [
            ([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 1), (1, 1, 1), (2, 0, 1)], 0),
            (
                [
                    (2, 1, 1),
                    (0, 1, 0),
                    (1, 1, 0),
                    (2, 1, 0),
                    (0, 0, 1),
                    (1, 0, 1),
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

        # Create Interventional Probability Query:
        # Format: P(Y=y | do(X=x), Z=z)
        query = Query.createInterventionalProb(
            Y=Y, T=X, X=Z, Y_value=1, T_value=1, X_value=0
        )

        # Evaluate query
        estimate = self.query_estimator.evaluate_interventional_prob(scm, query)
        self.assertIsNotNone(
            estimate, "Interventional probability estimate should not be None"
        )
        self.assertGreaterEqual(estimate, 0.0, "Probability should be non-negative")
        self.assertLessEqual(estimate, 1.0, "Probability should not exceed 1.0")
        print(f"Interventional Probability Estimate: {estimate}")

        # Also test through the general evaluate_query method
        general_estimate = self.query_estimator.evaluate_query(scm, query)
        self.assertEqual(round(estimate, 1), 0.6, "Estimate should round to 0.6")
        self.assertEqual(
            round(general_estimate, 1), 0.6, "General estimate should round to 0.6"
        )

    def test_evaluate_INTERVENTIONAL_PROB_without_conditioning(self):
        """
        Test interventional probability evaluation without conditioning variables.
        This tests the computation of P(Y=y | do(X=x)) without any additional conditioning.
        """
        # Create variables
        X = Variable(
            name="X",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )
        Y = Variable(
            name="Y",
            variable_type=VariableDataType.DISCRETE,
            num_discrete_values=2,
        )

        # Create SCM
        scm = SCM(
            variables=[X, Y],
            noise_distribution=NoiseDistribution.UNIFORM,
            noise_args=[0, 1],
        )

        # Manually set noise regions of exogenous variables
        [U_X_name] = scm.parents[X.name]
        noise_threshold_X = 0.5
        noise_threshold_Y = 0.5
        scm.variables[U_X_name].noise_regions = [noise_threshold_X]
        [U_Y_name] = scm.parents[Y.name]
        scm.variables[U_Y_name].noise_regions = [noise_threshold_Y]

        # Add X->Y edge
        scm.add_edges([(X, Y)])

        # Set mechanisms using simple custom functions
        # X is determined by its noise variable U_X: X = U_X
        scm.set_function(
            X,
            MechanismFamily.CUSTOM,
            custom_function=lambda parents: (
                parents[0].value > noise_threshold_X
            ).astype(int),
        )

        # Y is determined by X and its noise variable U_Y:
        # Y = 1 if X = 1 and U_Y > threshold, or if X = 0 and U_Y <= threshold
        # Y = 0 otherwise
        def y_mechanism(parents):
            # parents[0] is U_Y, parents[1] is X
            u_y_val = parents[0].value
            x_val = parents[1].value
            return (
                (x_val == 1) & (u_y_val > noise_threshold_Y)
                | (x_val == 0) & (u_y_val <= noise_threshold_Y)
            ).astype(int)

        scm.set_function(Y, MechanismFamily.CUSTOM, custom_function=y_mechanism)

        # Create Interventional Probability Query without conditioning: P(Y=1 | do(X=1))
        query = Query.createInterventionalProb(
            Y=Y, T=X, X=[], Y_value=1, T_value=1, X_value=[]
        )

        # Evaluate query
        estimate = self.query_estimator.evaluate_interventional_prob(scm, query)

        # Assertions
        self.assertIsNotNone(
            estimate, "Interventional probability estimate should not be None"
        )
        self.assertGreaterEqual(estimate, 0.0, "Probability should be non-negative")
        self.assertLessEqual(estimate, 1.0, "Probability should not exceed 1.0")

        # According to our mechanism, P(Y=1 | do(X=1)) = P(U_Y=1) = 0.5
        self.assertAlmostEqual(
            estimate,
            0.5,
            delta=0.1,
            msg="Estimate should be close to 0.5 based on our mechanism",
        )

        print(f"Interventional Probability without conditioning: {estimate}")

        # Also test through the general evaluate_query method
        general_estimate = self.query_estimator.evaluate_query(scm, query)
        self.assertAlmostEqual(
            general_estimate,
            0.5,
            delta=0.1,
            msg="General estimate should be close to 0.5 based on our mechanism",
        )


if __name__ == "__main__":
    unittest.main()
