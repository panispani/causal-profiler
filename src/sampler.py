from typing import List, Tuple, Any, Optional, Dict, Set
import numpy as np
from functools import wraps, reduce
import torch
import torch.nn as nn
from variable import Variable
from mechanism import create_mechanism
import operator
from constants import (
    NoiseDistribution,
    NoiseMode,
    VariableDataType,
    MechanismFamily,
    QueryType,
)
from collections import deque
from space_of_interest import SpaceOfInterest
from scm import SCM
from query import Query
from query_evaluator import QueryEvaluator


class Sampler:
    def __init__(self, space_of_interest: SpaceOfInterest):
        self.space_of_interest = space_of_interest
        self.n_samples = 10000  # 10k
        self.query_evaluator = QueryEvaluator(self.n_samples)

    def evaluate_query(self, scm: SCM, query: Query):
        # TODO: this function will be called directly when evaluating many queries as part of a loop
        return self.query_evaluator.evaluate_query(scm, query)
