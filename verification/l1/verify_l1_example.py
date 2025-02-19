"""
Example of how to use the L1-verification code.
"""

import os
import sys
import networkx as nx
import pandas as pd
import numpy as np

from markov_assumption import check_markov_assumption
from faithfulness_assumption import check_faithfulness_assumption

current_dir = os.path.dirname(os.path.realpath(__file__))
# Get the root directory of the project
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, os.pardir, "src"))
# Add the project root directory to the Python path
sys.path.insert(0, project_root)

from causal_profiler import CausalProfiler, ErrorMetric
from space_of_interest import (
    SpaceOfInterest,
    MechanismFamily,
    NoiseMode,
    NoiseDistribution,
    VariableDataType,
    QueryType,
)


def verify_markov_l1_with_profiler():
    # Build a space of interest
    space = SpaceOfInterest(
        number_of_nodes=(5, 5),
        variable_dimensionality=(1, 1),
        mechanism_family=MechanismFamily.TABULAR,
        expected_edges=2,  # "2 * N",
        noise_distribution=NoiseDistribution.UNIFORM,
        number_of_categories=3,
        noise_args=[0, 1],
        number_of_noise_regions="N",
        variable_type=VariableDataType.DISCRETE,
        markovian=True,
        semi_markovian=False,
        number_of_queries=1,
        query_type=QueryType.ATE,
        number_of_data_points=100,
    )

    # Create the profiler
    profiler = CausalProfiler(space_of_interest=space, metric=ErrorMetric.L2)
    # Generate data (and the underlying SCM graph)
    data, _, (graph_dict, index_to_var) = profiler.generate_samples_and_queries()

    # Convert the adjacency dictionary to a networkx DiGraph
    dag = nx.DiGraph()
    for node_idx in range(len(index_to_var)):
        dag.add_node(node_idx)
    for parent_idx, children_idxs in graph_dict.items():
        for child_idx in children_idxs:
            dag.add_edge(parent_idx, child_idx)

    # Create DataFrame
    # Flatten and concatenate all data along axis 1
    flattened_data = np.hstack([data[var] for var in index_to_var])
    # TODO: Create new column names for each dimension of a variable
    # column_names = [
    #     f"{var}_{dim}" if data[var].shape[1] > 1 else var
    #     for var in index_to_var
    #     for dim in range(data[var].shape[1])
    # ]
    column_names = list(range(len(index_to_var)))
    df_data = pd.DataFrame(flattened_data, columns=column_names)

    # Check Markov assumption
    markov_results = check_markov_assumption(
        causal_graph=dag,
        df_data=df_data,
        continuous_variables_list=[],
        max_nb_conditional_vars=2,
    )
    print("Markov assumption check results:")
    print(markov_results.head())

    # Check faithfulness
    faithfulness_results = check_faithfulness_assumption(
        causal_graph=dag,
        df_data=df_data,
        continuous_variables_list=[],
        max_nb_conditional_vars=2,
    )
    print("Faithfulness assumption check results:")
    print(faithfulness_results.head())


if __name__ == "__main__":
    verify_markov_l1_with_profiler()
