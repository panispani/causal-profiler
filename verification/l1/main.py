import os
import sys
import networkx as nx
import pandas as pd
import numpy as np
import random
import torch
from itertools import combinations
import time

current_dir = os.path.dirname(os.path.realpath(__file__))
# Get the root directory of the project
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, os.pardir, "src"))
# Add the project root directory to the Python path
sys.path.insert(0, project_root)


from verify_query_estimator_conditionals import verify_query_estimator_conditionals
from verify_query_estimator_ci import verify_query_estimator_conditional_independence
from verify_data_ci import verify_data_conditional_independence

from space_of_interest import (
    SpaceOfInterest,
    MechanismFamily,
    NoiseMode,
    NoiseDistribution,
    VariableDataType,
    QueryType,
)
from causal_profiler import CausalProfiler, ErrorMetric

# --------------------------------------------------
# Parameter grids
PARAMETER_GRID = "toy"
if PARAMETER_GRID == "test1":  # full
    NUM_VARIABLES_LIST = range(3, 21)
    EDGES_RATIOS = [0.2, 0.4, 0.6, 0.8, 1.0]
    NUM_CATEGORIES_LIST = [2, 3, 4, 5, 7, 10]
    NUM_NOISE_REGIONS_LIST = [2, 10, 30, 50, 100, 200, 500]
    DATASET_SIZES = [100000]
    SAMPLES_PER_COMBO = 2  # how many SCM draws per combo
elif PARAMETER_GRID == "test2":
    NUM_VARIABLES_LIST = range(3, 6)
    EDGES_RATIOS = [0.2, 0.4]
    NUM_CATEGORIES_LIST = [2, 3]
    NUM_NOISE_REGIONS_LIST = [2, 10]
    DATASET_SIZES = [5]
    SAMPLES_PER_COMBO = 1
elif PARAMETER_GRID == "test3":
    NUM_VARIABLES_LIST = range(3, 7)
    EDGES_RATIOS = [0.2, 0.4, 0.6]
    NUM_CATEGORIES_LIST = [2, 3]
    NUM_NOISE_REGIONS_LIST = [2, 10, 30]
    DATASET_SIZES = [100000]
    SAMPLES_PER_COMBO = 1
elif PARAMETER_GRID == "toy":
    NUM_VARIABLES_LIST = range(3, 4)
    EDGES_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5]
    NUM_CATEGORIES_LIST = [3]
    NUM_NOISE_REGIONS_LIST = [3]
    DATASET_SIZES = [5000]
    SAMPLES_PER_COMBO = 1

PROP_HIDDEN_LIST = [0.0]
SEED = 43

# For reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def run_conditional_verifications():
    """
    Main function that loops over parameter combos, generates an SCM and data,
    and then calls:
      - verify_data_conditional_independence
      - verify_query_estimator_conditional_independence
      - verify_query_estimator_conditionals
    """

    # Three separate accumulators for summarizing each of the tests
    single_conditionals_records = []  # for verify_query_estimator_conditionals(A|C)
    data_ci_records = []  # for verify_data_conditional_independence(A,B|C)
    estimator_ci_records = (
        []
    )  # for verify_query_estimator_conditional_independence(A,B|C)

    conditional_time_total = 0.0
    conditional_count = 0
    data_ci_time_total = 0.0
    data_ci_count = 0
    est_ci_time_total = 0.0
    est_ci_count = 0

    for N in NUM_VARIABLES_LIST:
        for edge_ratio in EDGES_RATIOS:
            for hidden_prop in PROP_HIDDEN_LIST:
                for num_cats in NUM_CATEGORIES_LIST:
                    for noise_regions in NUM_NOISE_REGIONS_LIST:
                        for dataset_size in DATASET_SIZES:
                            print(
                                f"\n--- PARAMS: N={N}, Edge Ratio={edge_ratio}, Hidden Prop={hidden_prop}, "
                                f"Num Cats={num_cats}, Noise Regions={noise_regions}, Data Size={dataset_size} ---"
                            )

                            # Build a SpaceOfInterest
                            expected_edges = int(edge_ratio * N * (N - 1))
                            space = SpaceOfInterest(
                                number_of_nodes=(N, N),
                                variable_dimensionality=(1, 1),
                                expected_edges=str(expected_edges),
                                mechanism_family=MechanismFamily.TABULAR,
                                noise_distribution=NoiseDistribution.UNIFORM,
                                noise_args=[-1, 1],
                                number_of_noise_regions=str(noise_regions),
                                variable_type=VariableDataType.DISCRETE,
                                number_of_categories=(num_cats, num_cats),
                                proportion_of_hidden_variables=hidden_prop,
                                number_of_queries=1,  # not testing the queries here
                                query_type=QueryType.CONDITIONAL,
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

                                # Convert adjacency to networkx DiGraph
                                dag = nx.DiGraph()
                                for node_idx in range(len(index_to_var)):
                                    dag.add_node(node_idx)
                                for parent_idx, children_idxs in graph_dict.items():
                                    for child_idx in children_idxs:
                                        dag.add_edge(parent_idx, child_idx)

                                ##########################################################
                                # (A) Verify single-variable distributions: P(A|C)
                                # For each variable A, pick all subsets C of size 1..3
                                # from the other variables in the DAG.
                                ##########################################################
                                var_names = [index_to_var[i] for i in dag.nodes()]
                                for A_name in var_names:
                                    others = [v for v in var_names if v != A_name]
                                    # All combos of size 1, 2, or 3
                                    possible_C_sets = []
                                    for r in [1, 2, 3]:
                                        for combo in combinations(others, r):
                                            possible_C_sets.append(list(combo))

                                    # Evaluate for each combo
                                    for C_names in possible_C_sets:
                                        start_time = time.time()
                                        cond_res = verify_query_estimator_conditionals(
                                            query_estimator=profiler.sampler.query_estimator,
                                            scm=profiler.sampler._scm,
                                            A=A_name,
                                            C=C_names,
                                            data_dict=data_dict,
                                            use_multi_query=False,  # multi-query not implemented
                                            js_threshold=0.05,
                                            aggregation_method="mean",
                                            n_samples=50000,
                                            min_count=2,
                                        )
                                        end_time = time.time()
                                        conditional_time_total += end_time - start_time
                                        conditional_count += 1
                                        rec = {
                                            key: cond_res[key]
                                            for key in [
                                                "agreement_accepted",
                                                "aggregation",
                                                "threshold",
                                                "aggregation_method",
                                                "num_c_values",
                                                "num_queries",
                                            ]
                                            # "test_type": "single_conditional",
                                            # "A": A_name,
                                            # "C": C_names,
                                            # **cond_res,
                                            # "N": N,
                                            # "edge_ratio": edge_ratio,
                                            # "hidden_prop": hidden_prop,
                                            # "num_cats": num_cats,
                                            # "noise_regions": noise_regions,
                                            # "dataset_size": dataset_size,
                                        }
                                        single_conditionals_records.append(rec)

                                ##########################################################
                                # (B) Verify conditional independence: A ⟂ B | C_set
                                # For each pair (A,B), pick C combos of size 1..3 from the rest.
                                # Skip if DAG does not show that A,B are d-separated by C.
                                ##########################################################
                                var_to_index = {}
                                for idx, var_name in enumerate(index_to_var):
                                    var_to_index[var_name] = idx
                                for i in range(len(var_names)):
                                    for j in range(i + 1, len(var_names)):
                                        A_name = var_names[i]
                                        B_name = var_names[j]

                                        # The set of all other variables (besides A,B)
                                        other_vars = [
                                            v
                                            for v in var_names
                                            if v not in (A_name, B_name)
                                        ]

                                        # Generate combos of size 1..3
                                        c_sets = []
                                        for r in [1, 2, 3]:
                                            for combo in combinations(other_vars, r):
                                                c_sets.append(list(combo))

                                        for C_names in c_sets:
                                            # Check if d-separation is satisfied
                                            # If not, skip

                                            A_node_idx = var_to_index.get(A_name, None)
                                            B_node_idx = var_to_index.get(B_name, None)
                                            C_nodes_idxs = [
                                                var_to_index.get(c, None)
                                                for c in C_names
                                            ]

                                            if (
                                                A_node_idx is None
                                                or B_node_idx is None
                                                or any(c is None for c in C_nodes_idxs)
                                            ):
                                                print(
                                                    "Warning: One or more variable names None! This is 100% a bug"
                                                )
                                                continue

                                            if not nx.d_separated(
                                                dag,
                                                {A_node_idx},
                                                {B_node_idx},
                                                set(C_nodes_idxs),
                                            ):
                                                continue

                                            # (B) Data-based test
                                            start_time = time.time()
                                            data_ci_res = (
                                                verify_data_conditional_independence(
                                                    data_dict=data_dict,
                                                    A=A_name,
                                                    B=B_name,
                                                    C_set=C_names,
                                                    alpha=0.05,
                                                    correction="BH",
                                                )
                                            )
                                            end_time = time.time()
                                            data_ci_time_total += end_time - start_time
                                            data_ci_count += 1
                                            data_ci_rec = {
                                                key: data_ci_res[key]
                                                for key in [
                                                    "alpha",
                                                    "correction",
                                                    "independence_accepted",
                                                ]
                                                # "test_type": "data_cond_indep",
                                                # "A": A_name,
                                                # "B": B_name,
                                                # "C": C_names,
                                                # **data_ci_res,
                                                # "N": N,
                                                # "edge_ratio": edge_ratio,
                                                # "hidden_prop": hidden_prop,
                                                # "num_cats": num_cats,
                                                # "noise_regions": noise_regions,
                                                # "dataset_size": dataset_size,
                                            }
                                            data_ci_records.append(data_ci_rec)

                                            # (C) Estimator-based test
                                            start_time = time.time()
                                            est_ci_res = verify_query_estimator_conditional_independence(
                                                query_estimator=profiler.sampler.query_estimator,
                                                scm=profiler.sampler._scm,
                                                A=A_name,
                                                B=B_name,
                                                C_set=C_names,
                                                data_dict=data_dict,
                                                use_multi_query=False,  # multi-query not implemented
                                                js_threshold=0.15,
                                                aggregation_method="median",  # to defend against outliers -> extremely large error due to lack of data
                                                n_samples=50000,
                                            )
                                            end_time = time.time()
                                            est_ci_time_total += end_time - start_time
                                            est_ci_count += 1
                                            est_ci_rec = {
                                                key: est_ci_res[key]
                                                for key in [
                                                    "aggregation",
                                                    "independence_accepted",
                                                    "threshold",
                                                    "aggregation_method",
                                                    "num_queries",
                                                ]
                                                # "test_type": "est_cond_indep",
                                                # "A": A_name,
                                                # "B": B_name,
                                                # "C": C_names,
                                                # **est_ci_res,
                                                # "N": N,
                                                # "edge_ratio": edge_ratio,
                                                # "hidden_prop": hidden_prop,
                                                # "num_cats": num_cats,
                                                # "noise_regions": noise_regions,
                                                # "dataset_size": dataset_size,
                                            }
                                            estimator_ci_records.append(est_ci_rec)

    ###################################################
    # Convert to DataFrames
    ###################################################
    single_cond_df = pd.DataFrame(single_conditionals_records)
    data_ci_df = pd.DataFrame(data_ci_records)
    estimator_ci_df = pd.DataFrame(estimator_ci_records)

    # Print and save
    print("---- Single Conditionals (A|C) Results (5 rows sample) ----")
    print(single_cond_df.head())
    single_cond_df.to_csv("single_conditionals_results.csv", index=False)

    print("---- Data-based CI (A,B|C) Results (5 rows sample) ----")
    print(data_ci_df.head())
    data_ci_df.to_csv("data_ci_results.csv", index=False)

    print("---- Estimator-based CI (A,B|C) Results (5 rows sample) ----")
    print(estimator_ci_df.head())
    estimator_ci_df.to_csv("estimator_ci_results.csv", index=False)

    # Print total and average times
    if conditional_count > 0:
        print(
            f"verify_query_estimator_conditionals: total={conditional_time_total:.2f}s, average={conditional_time_total/conditional_count:.4f}s"
        )
    if data_ci_count > 0:
        print(
            f"verify_data_conditional_independence: total={data_ci_time_total:.2f}s, average={data_ci_time_total/data_ci_count:.4f}s"
        )
    if est_ci_count > 0:
        print(
            f"verify_query_estimator_conditional_independence: total={est_ci_time_total:.2f}s, average={est_ci_time_total/est_ci_count:.4f}s"
        )

    ###################################################
    # Simple result inspection (not needed, mainly for debugging)
    ###################################################
    def print_positive_percentage(df, column, title):
        if column not in df.columns:
            return
        counts = df[column].value_counts(normalize=True) * 100
        true_percentage = counts.get(
            True, 0
        )  # Get percentage of True values, default to 0 if missing
        print(f"{title}: True is \033[1m{true_percentage:.2f}%\033[0m")

    print_positive_percentage(
        single_cond_df, "agreement_accepted", "Agreement Accepted (A|C)"
    )
    print_positive_percentage(
        data_ci_df, "independence_accepted", "Independence Accepted (Data)"
    )
    print_positive_percentage(
        estimator_ci_df, "independence_accepted", "Independence Accepted (Estimator)"
    )


if __name__ == "__main__":
    run_conditional_verifications()
