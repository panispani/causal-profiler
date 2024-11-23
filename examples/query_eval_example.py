import os
import sys
import torch
import numpy as np
import random
from typing import List
import multiprocessing as mp
import json
from collections import defaultdict, deque

# Seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

current_dir = os.path.dirname(os.path.realpath(__file__))
# Get the root directory of the project
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, "src"))
# Add the project root directory to the Python path
sys.path.insert(0, project_root)

from constants import (
    NoiseDistribution,
    NoiseMode,
    VariableDataType,
    MechanismFamily,
    NeuralNetworkType,
)
from scm import SCM
from variable import Variable
from sampler import Sampler
from query import Query
from space_of_interest import SpaceOfInterest


def evaluate_ATE_simple_SCM():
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
    sampler = Sampler(space_of_interest=SpaceOfInterest)
    estimate = sampler.evaluate_query(scm, query)
    print(f"Estimate: {estimate}")


def main():
    print("1. Evaluating ATE on a simple SCM")
    evaluate_ATE_simple_SCM()


if __name__ == "__main__":
    main()
