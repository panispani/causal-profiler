from typing import List, Tuple, Any, Optional, Dict, Set, Union
import random
import math
import copy
import numpy as np
from functools import wraps, reduce
from itertools import product
from collections import deque, defaultdict
import torch
import torch.nn as nn
from variable import Variable
from mechanism import create_mechanism
import operator
from constants import (
    NoiseMode,
    MechanismFamily,
    NoiseDistribution,
    VariableDataType,
    QueryType,
    ErrorMetric,
)
from space_of_interest import SpaceOfInterest
from scm import SCM
from query import Query
from query_evaluator import QueryEvaluator


class Sampler:
    def __init__(
        self, space_of_interest: SpaceOfInterest, return_adjacency_matrix: bool = False
    ):
        self.space_of_interest = space_of_interest
        self.n_samples = 10000  # 10k, for queries evaluation
        self.query_evaluator = QueryEvaluator(self.n_samples)
        self.return_adjacency_matrix = return_adjacency_matrix

    def sample_discrete_function(
        self, input_vars: List[Variable], output_var: List[Variable]
    ):
        """
        Samples an unbiased discrete function from input_vars to output_var.

        Args:
            input_vars (list): A list of Variable objects (input variables).
            output_var (Variable): A Variable object (output variable).

        Returns:
            list: A "mechanism" format definition of the function.
        """
        # Get the range of values for each input variable
        input_ranges = [range(var.num_discrete_values) for var in input_vars]
        # Get the range of values for the output variable
        output_range = range(output_var.num_discrete_values)

        # Generate all possible input combinations
        input_combinations = list(product(*input_ranges))

        # Randomly assign output values to input combinations
        random_output_assignments = random.choices(
            output_range, k=len(input_combinations)
        )

        # Group input combinations by their assigned output value
        mechanism = {}
        for inp, out in zip(input_combinations, random_output_assignments):
            mechanism.setdefault(out, []).append(inp)

        # Convert to the required "mechanism" format
        mechanism_list = [(inputs, output) for output, inputs in mechanism.items()]

        return mechanism_list
