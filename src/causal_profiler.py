from typing import List, Tuple, Any, Optional, Dict, Set, Union, Callable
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
from sampler import Sampler


class CausalProfiler:
    def __init__(
        self,
        space_of_interest: SpaceOfInterest,
        # metric is either a predefined ErrorMetric OR a function defined by the user
        # the first argument of the function will be the estimated values by the user and the second one the target ones
        # TODO: make this a docstring
        metric=Union[str, ErrorMetric, Callable[[np.ndarray, np.ndarray], float]],
        return_adjacency_matrix: bool = False,
        n_samples=10000,
    ):
        self.sampler = Sampler(
            space_of_interest=space_of_interest,
            return_adjacency_matrix=return_adjacency_matrix,
            n_samples=n_samples,
        )
        if isinstance(metric, str):
            metric = ErrorMetric(metric)
        self.metric = metric

    def set_metric(self, metric):
        self.metric = metric

    def generate_samples_and_queries(
        self,
    ) -> Tuple[
        Dict[str, np.ndarray],
        List[Tuple[Query, float]],
        Union[Dict[str, List[str]], np.ndarray],
    ]:
        return self.sampler.generate_samples_and_queries()

    def evaluate_error(
        self,
        estimated: List[float],
        target: List[float],
    ) -> float:
        """
        Evaluate error/distance between predicted and actual query estimates.

        Args:
            estimated: a list of floats [E1',E2',...,EN'] of user estimates.
            target: a list of floats [E1,...,EN].
        Returns:
            A single float representing the computed error.
        """
        # Extract predicted values if they come as (Q, E)
        if len(target) == 0:
            raise ValueError("Predicted list is empty.")
        if isinstance(estimated[0], tuple):
            # means predicted is [(Q, E), ...]
            pred_values = [pe[1] for pe in estimated]
        else:
            # predicted is already [E1, E2, ...]
            pred_values = estimated

        pred_values = np.array(pred_values, dtype=float)
        actual_values = np.array(target, dtype=float)

        if pred_values.shape != actual_values.shape:
            raise ValueError("predicted and actual must have the same length.")

        if callable(self.metric):
            return self.metric(pred_values, actual_values)

        elif self.metric == ErrorMetric.L1:
            # Mean L1 distance
            return np.mean(np.abs(pred_values - actual_values))

        elif self.metric == ErrorMetric.L2:
            # Mean L2 (Euclidean) distance
            # L2 can be interpreted as sqrt of mean squared error
            return np.sqrt(np.mean((pred_values - actual_values) ** 2))

        elif self.metric == ErrorMetric.MSE:
            return np.mean((pred_values - actual_values) ** 2)

        elif self.metric == ErrorMetric.MAPE:
            # MAPE = mean(|(pred - actual)/actual|)*100
            # Need to handle division by zero
            denom = actual_values.copy()
            denom[denom == 0] = 1e-10  # small constant to avoid division by zero
            return np.mean(np.abs((pred_values - actual_values) / denom)) * 100

        elif self.metric == ErrorMetric.HAMMING:
            # Hamming distance: fraction of positions where predictions differ from actual
            return np.mean(pred_values != actual_values)

        elif self.metric == ErrorMetric.COSINE:
            # Cosine distance = 1 - cosine similarity
            # cosine similarity = dot(a,b)/(||a||*||b||)
            dot = np.dot(pred_values, actual_values)
            norm_a = np.linalg.norm(pred_values)
            norm_b = np.linalg.norm(actual_values)
            if norm_a == 0 or norm_b == 0:
                # If either vector is zero vector, cosine distance could be defined as 1
                # because they are orthogonal (or undefined)
                return 1.0
            cosine_similarity = dot / (norm_a * norm_b)
            return 1.0 - cosine_similarity

        else:
            raise ValueError(f"Unknown error metric: {self.metric}")
