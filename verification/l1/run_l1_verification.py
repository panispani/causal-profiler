"""
Integrate L1 verification (Markov, faithfulness checks) with CausalProfiler
to generate and test many SCMs under different parameter combos.

TLDR:
- Defines parameter grids (like NUM_VARIABLES_LIST, EDGES_RATIOS, etc.).
- Loops over each parameter combination to build a SpaceOfInterest.
- Instantiates the CausalProfiler.
- Runs generate_samples_and_queries() multiple times.
- Extracts the adjacency dictionary from the generated SCM.
- Converts it to a networkx.DiGraph.
- Calls L1 checks (Markov and Faithfulness).
- Stores or prints the verification results.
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

from space_of_interest import (
    SpaceOfInterest,
    MechanismFamily,
    NoiseMode,
    NoiseDistribution,
    VariableDataType,
    QueryType,
)
from causal_profiler import CausalProfiler, ErrorMetric


# Parameter grids
NUM_VARIABLES_LIST = range(3, 6)  # range(3, 21) # [3..20]
EDGES_RATIOS = [0.2, 0.4]  # [0.2, 0.4, 0.6, 0.8, 1.0]
PROP_HIDDEN_LIST = [0.0, 0.1]  # [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
NUM_CATEGORIES_LIST = [2, 3]  # [2, 3, 4, 5, 7, 10]
NUM_NOISE_REGIONS_LIST = [2, 10]  # [2, 10, 30, 50, 100, 200, 500] # [2, 3, 4, 5, 6, 7]
DATASET_SIZES = [100]  # [1]
SAMPLES_PER_COMBO = 2  # how many SCM draws per combo # 10
NUM_QUERIES = 3  # queries per SCM # 10


def run_l1_verification():
    """
    Main function that loops over parameter combinations, generates SCMs/data,
    and runs Markov & faithfulness checks.
    """

    all_results = []  # Accumulate results here

    for N in NUM_VARIABLES_LIST:
        for edge_ratio in EDGES_RATIOS:
            for hidden_prop in PROP_HIDDEN_LIST:
                for num_cats in NUM_CATEGORIES_LIST:
                    for noise_regions in NUM_NOISE_REGIONS_LIST:
                        for dataset_size in DATASET_SIZES:

                            # Build a SpaceOfInterest for each combo
                            expected_edges = int(edge_ratio * N * (N - 1))
                            space = SpaceOfInterest(
                                # N nodes, single dimensional
                                number_of_nodes=(N, N),
                                variable_dimensionality=(1, 1),
                                # edges
                                expected_edges=str(expected_edges),
                                # discrete mechanism
                                mechanism_family=MechanismFamily.TABULAR,
                                # noise & variable specs
                                noise_distribution=NoiseDistribution.UNIFORM,
                                noise_args=[-1, 1],
                                number_of_noise_regions=str(noise_regions),
                                variable_type=VariableDataType.DISCRETE,
                                number_of_categories=(num_cats, num_cats),
                                # hidden variables
                                proportion_of_hidden_variables=hidden_prop,
                                # queries
                                number_of_queries=NUM_QUERIES,
                                query_type=QueryType.CONDITIONAL,
                                # dataset
                                number_of_data_points=dataset_size,
                            )

                            # Create a profiler
                            profiler = CausalProfiler(
                                space_of_interest=space,
                                metric=ErrorMetric.L2,
                                return_adjacency_matrix=False,
                            )

                            # Generate multiple SCMs/data for each combo
                            for _ in range(SAMPLES_PER_COMBO):
                                (
                                    data_dict,
                                    (queries, estimates),
                                    (graph_dict, index_to_var),
                                ) = profiler.generate_samples_and_queries()

                                # Convert the adjacency dictionary to a networkx DiGraph
                                dag = nx.DiGraph()
                                for node_idx in range(len(index_to_var)):
                                    dag.add_node(node_idx)
                                for parent_idx, children_idxs in graph_dict.items():
                                    for child_idx in children_idxs:
                                        dag.add_edge(parent_idx, child_idx)

                                # Create DataFrame
                                # Flatten and concatenate all data along axis 1
                                flattened_data = np.hstack(
                                    [data_dict[var] for var in index_to_var]
                                )
                                # TODO: Create new column names for each dimension of a variable
                                # column_names = [
                                #     f"{var}_{dim}" if data[var].shape[1] > 1 else var
                                #     for var in index_to_var
                                #     for dim in range(data[var].shape[1])
                                # ]
                                column_names = list(range(len(index_to_var)))
                                df_data = pd.DataFrame(
                                    flattened_data, columns=column_names
                                )

                                # Run Markov assumption checks
                                markov_res = check_markov_assumption(
                                    causal_graph=dag,
                                    df_data=df_data,
                                    variables_to_ignore=[],
                                    max_nb_conditional_vars=2,
                                    confidence_level=0.95,
                                    validity_criterion="koehler",
                                    continuous_variables_list=[],  # Everything is discrete here
                                    statistic_args={"k": 5},
                                    test_args={
                                        "k_perm": 10,
                                        "n_trials": 1000,
                                        "subsample_size": None,
                                        "n_jobs": 2,
                                    },
                                )

                                # Run faithfulness assumption checks
                                faithfulness_res = check_faithfulness_assumption(
                                    causal_graph=dag,
                                    df_data=df_data,
                                    variables_to_ignore=[],
                                    only_discrete_variables=True,  # Everything is discrete here
                                    max_nb_conditional_vars=2,
                                    confidence_level=0.95,
                                    validity_criterion="koehler",
                                    continuous_variables_list=[],  # none
                                    statistic_args={"k": 5},
                                    test_args={
                                        "k_perm": 10,
                                        "n_trials": 1000,
                                        "subsample_size": None,
                                        "n_jobs": 2,
                                    },
                                )

                                # Summarize or flatten them as needed
                                summary_dict = {
                                    "N": N,
                                    "edge_ratio": edge_ratio,
                                    "hidden_prop": hidden_prop,
                                    "num_cats": num_cats,
                                    "noise_regions": noise_regions,
                                    "dataset_size": dataset_size,
                                    "num_failed_markov": (
                                        ~markov_res[
                                            "test_respected_in_graph"
                                        ].dropna()  # Drop None values before negation
                                    ).sum(),
                                    "num_tests_markov": markov_res[
                                        "test_respected_in_graph"
                                    ]
                                    .notna()
                                    .sum(),  # Count only non-None tests
                                    "num_failed_faithfulness": (
                                        ~faithfulness_res[
                                            "test_respected_in_graph"
                                        ].dropna()  # Drop None values before negation
                                    ).sum(),
                                    "num_tests_faithfulness": faithfulness_res[
                                        "test_respected_in_graph"
                                    ]
                                    .notna()
                                    .sum(),  # Count only non-None tests
                                }
                                all_results.append(summary_dict)

    # 8. Convert `all_results` to DataFrame or do some aggregated analysis
    all_results_df = pd.DataFrame(all_results)
    print("---- Summary of L1 Verification Results ----")
    print(all_results_df)

    # Save to CSV or return the results if you wish
    all_results_df.to_csv("l1_verification_summary.csv", index=False)


if __name__ == "__main__":
    run_l1_verification()
