import tyro
import json
from space_of_interest import SpaceOfInterest
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np


@dataclass
class Config:
    # SCM space
    number_of_nodes: Tuple[int, int] = (5, 15)
    """>= 1, range as a tuple"""
    variable_dimensionality: int = 1
    """>= 1"""
    function_family: str = "linear"
    """'nn' or 'linear' or 'tabular'"""
    mechanism_args: str = "FF,4"
    """Comma-separated values (e.g., 'FF,4') to be converted to a list"""
    expected_degree: str = ""
    """Any string"""
    noise_mode: str = "additive"
    """'functional', 'additive', 'multiplicative'"""
    noise_distribution: str = "uniform"
    """'uniform', 'gaussian', or 'gaussian-mixture'"""
    noise_args: str = "-1,1"
    """Comma-separated values (e.g., '-1,1') to be converted to a list"""
    variable_type: str = "continuous"
    """'continuous' or 'discrete'. We assume a variable and its noise have the same type"""
    markovian: bool = False
    """Binary"""
    semi_markovian: bool = False
    """Binary, cannot both be true with markovian"""
    control_positivity: bool = False
    """Binary"""
    causal_graph: Optional[str] = None
    """Filename string or None"""
    # Query Space
    number_of_queries: int = 1
    """> 0"""
    query_type: str = "conditional"
    """'conditional', 'CATE', 'ATE', 'ITE', 'Ctf-DE', 'Ctf-IE', 'Ctf-SE'"""
    specific_query: Optional[str] = None
    """Specific query string or None"""
    # Data space
    number_of_data_points: int = 100
    """> 0"""
    # Seed
    seed: int = 42


def main():
    args = tyro.cli(Config)
    np.random.seed(args.seed)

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
        function_family=args.function_family,
        mechanism_args=args.mechanism_args,
        expected_degree=args.expected_degree,
        noise_mode=args.noise_mode,
        noise_distribution=args.noise_distribution,
        noise_args=args.noise_args,
        variable_type=args.variable_type,
        markovian=args.markovian,
        semi_markovian=args.semi_markovian,
        causal_graph=args.causal_graph,
        control_positivity=args.control_positivity,
        number_of_queries=args.number_of_queries,
        query_type=args.query_type,
        specific_query=args.specific_query,
        number_of_data_points=args.number_of_data_points,
    )

    print(json.dumps(space_of_interest.to_dict(), indent=4))


if __name__ == "__main__":
    main()
