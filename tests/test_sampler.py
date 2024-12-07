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


if __name__ == "__main__":
    unittest.main()
