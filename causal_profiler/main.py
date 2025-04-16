import tyro
import json
from space_of_interest import SpaceOfInterest
from dataclasses import dataclass
from typing import Tuple, Optional, Union
import numpy as np
import random
import torch
from constants import (
    VariableDataType,
    MechanismFamily,
    NoiseMode,
    NoiseDistribution,
    QueryType,
    EnumEncoder,
)


@dataclass
class Config:
    # SCM space
    number_of_nodes: Tuple[int, int] = (5, 15)
    """Range of the number of nodes allowed, both numbers should be >= 1"""
    variable_dimensionality: Tuple[int, int] = (1, 10)
    """Range of possible variable dimensionality, should be >= 1"""
    mechanism_family: MechanismFamily = MechanismFamily.LINEAR
    """'nn' or 'linear' or 'tabular'"""
    mechanism_args: str = "FF,4"
    """Comma-separated values (e.g., 'FF,4') to be converted to a list"""
    expected_edges: str = ""
    """
    An expression that evaluates to the expeted degree
    e.g. (1, 5), 6, log(N) where V is the number of nodes and (x, y) is range
    """
    number_of_categories: str = "2"
    """
    Only used when the variables are discrete. Specify a range of values for the number
    of categories of each discrete variable e.g. (2, 3), (2, 2)
    """
    noise_mode: NoiseMode = NoiseMode.ADDITIVE
    """How noise variables are incorporated in the structural equation"""
    noise_distribution: NoiseDistribution = NoiseDistribution.UNIFORM
    """Distribution of noise variables"""
    noise_args: str = "-1,1"
    """Comma-separated values (e.g., '-1,1') to be converted to a list"""
    number_of_noise_regions: str = "V"
    """
    Used to specify the number of noise regions in mechanisms
    This is an indicator of stochasticity/complexity. The more the
    number of noise regions, the more random / stochastic is the mechanism
    'V_to_PA' is a variable that can be used in any expression. it indicates
    |V|^Product(|PA(V)|) or \\Omega(V)^\\Omega(PA(V))
    N is the number of nodes, V is the number of values the variable takes
    number_of_noise_regions defaults to 'V'
    Examples:
        1 - deterministic mechanism
        3 - any positive integer
        V - or any python expression
        (1, N) - interval
        V_to_PA/2
    """
    variable_type: VariableDataType = VariableDataType.CONTINUOUS
    """'continuous' or 'discrete'. We assume a variable and its noise have the same type"""
    markovian: bool = False
    """Binary"""
    semi_markovian: bool = False
    """Binary, cannot both be true with markovian"""
    proportion_of_hidden_variables: float = 0.0
    """
    The proportion of the endogenous variables that will be hidden
    from the returned graph/queries/data.
    Must be a float in the range [0.0, 1.0], where:
    - `0.0` means no variables are hidden.
    - `1.0` means all endogenous variables are hidden.
    Defaults to 0.0.
    """
    control_positivity: bool = False
    """Binary"""
    causal_graph: Optional[str] = None
    """Filename string or None"""
    # Query Space
    number_of_queries: int = 1
    """Number of queries to be returned per sample, should be > 0"""
    query_type: QueryType = QueryType.CONDITIONAL
    """Type of query to be returned"""
    specific_query: Optional[str] = None
    """Specific query string or None"""
    # Data space
    number_of_data_points: int = 100
    """
    Number of data points to return.
    These data points are used to answer causal queries.
    The value should be greater than 0.
    """
    # Seed
    seed: int = 42


def main():
    args = tyro.cli(Config)

    # Seed for reproducility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Convert mechanism_args and noise_args from comma-separated strings to lists
    def _try_cast(value):
        try:
            return int(value)
        except ValueError:
            return value

    args.mechanism_args = [_try_cast(value) for value in args.mechanism_args.split(",")]
    args.noise_args = [_try_cast(value) for value in args.noise_args.split(",")]

    space_of_interest = SpaceOfInterest(
        number_of_nodes=args.number_of_nodes,
        variable_dimensionality=args.variable_dimensionality,
        mechanism_family=args.mechanism_family,
        mechanism_args=args.mechanism_args,
        expected_edges=args.expected_edges,
        noise_mode=args.noise_mode,
        number_of_categories=args.number_of_categories,
        noise_distribution=args.noise_distribution,
        noise_args=args.noise_args,
        number_of_noise_regions=args.number_of_noise_regions,
        variable_type=args.variable_type,
        markovian=args.markovian,
        semi_markovian=args.semi_markovian,
        proportion_of_hidden_variables=args.proportion_of_hidden_variables,
        causal_graph=args.causal_graph,
        control_positivity=args.control_positivity,
        number_of_queries=args.number_of_queries,
        query_type=args.query_type,
        specific_query=args.specific_query,
        number_of_data_points=args.number_of_data_points,
    )

    # s = Sampler(space_of_interest)
    # s.get()
    print(json.dumps(space_of_interest.to_dict(), indent=4, cls=EnumEncoder))


if __name__ == "__main__":
    main()
