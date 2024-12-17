import unittest
import numpy as np
from scm import SCM
from variable import Variable
from constants import NoiseMode
from mechanism import *


class TestAddNoiseToMechanism(unittest.TestCase):
    def setUp(self):
        pass

    def test_additive_noise(self):
        expression = np.ones((10, 3))  # Deterministic expression
        noise1 = Variable(name="Noise1", value=np.ones((10, 1)) * 2, dimensionality=1)
        noise2 = Variable(name="Noise2", value=np.ones((10, 3)) * 3, dimensionality=3)

        result = add_noise_to_mechanism(
            expression, [noise1, noise2], NoiseMode.ADDITIVE
        )

        expected = np.ones((10, 3)) + 2 + 3  # Each entry should be 6
        np.testing.assert_array_equal(result, expected)

    def test_multiplicative_noise(self):
        expression = np.ones((5, 2))  # Deterministic expression
        noise1 = Variable(name="Noise1", value=np.ones((5, 1)) * 2, dimensionality=1)
        noise2 = Variable(name="Noise2", value=np.ones((5, 2)) * 3, dimensionality=2)

        result = add_noise_to_mechanism(
            expression, [noise1, noise2], NoiseMode.MULTIPLICATIVE
        )

        expected = np.ones((5, 2)) * 2 * 3  # Each entry should be 6
        np.testing.assert_array_equal(result, expected)

    def test_unchanged_when_no_noise(self):
        expression = np.ones((10, 3))
        result = add_noise_to_mechanism(expression, [], NoiseMode.ADDITIVE)

        assert np.array_equal(result, expression)

    def test_unchanged_when_functional_noise(self):
        expression = np.ones((10, 3))  # Deterministic expression
        noise1 = Variable(name="Noise1", value=np.ones((10, 1)) * 2, dimensionality=1)
        noise2 = Variable(name="Noise2", value=np.ones((10, 3)) * 3, dimensionality=3)

        result = add_noise_to_mechanism(
            expression, [noise1, noise2], NoiseMode.FUNCTIONAL
        )

        assert np.array_equal(result, expression)


class TestLinearFunction(unittest.TestCase):
    def test_linear_function(self):
        X = Variable(name="X", value=np.random.randn(10, 3), dimensionality=3)
        Y = Variable(name="Y", value=np.random.randn(10, 2), dimensionality=2)
        linear_function = create_linear_function(
            variable_dimensionality=4,
            parents=[X, Y],
            noise_mode=NoiseMode.ADDITIVE,
        )
        output = linear_function()
        self.assertEqual(output.shape, (10, 4))  # Check batch_size and output_dim


class TestNNFunction(unittest.TestCase):
    def test_nn_function(self):
        X = Variable(name="X", value=np.random.randn(10, 3), dimensionality=3)
        Y = Variable(name="Y", value=np.random.randn(10, 2), dimensionality=2)
        nn_function = create_nn_function(
            variable_dimensionality=4,
            parents=[X, Y],
            noise_mode=NoiseMode.ADDITIVE,
            mechanism_args=[NeuralNetworkType.FEEDFORWARD, 10, 10],  # Hidden layers
        )
        output = nn_function()
        self.assertEqual(output.shape, (10, 4))  # Check batch_size and output_dim


class TestTabularFunction(unittest.TestCase):
    def test_tabular_mechanism(self):
        # Define dummy parent variables with values
        X = Variable(
            name="X", value=np.array([[0, 0], [1, 1], [0, 1]]), dimensionality=2
        )
        Y = Variable(name="Y", value=np.array([[0], [1], [0]]), dimensionality=1)

        # Define tabular mechanism arguments
        mechanism_args = [
            ([(0, 0, 0)], 1),
            ([(1, 1, 1)], 2),
            ([(0, 1, 0)], 3),
        ]

        # Create the mechanism
        tabular_mechanism = create_tabular_function(
            parents=[X, Y], mechanism_args=mechanism_args
        )

        # Compute the output
        output = tabular_mechanism()

        # Expected output
        expected_output = np.array([[1], [2], [3]])

        # Assert equality
        np.testing.assert_array_equal(output, expected_output)
        self.assertEqual(output.dtype, np.int64)


if __name__ == "__main__":
    unittest.main()
