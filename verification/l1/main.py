import os
import sys
import networkx as nx
import pandas as pd
import numpy as np
import random
import torch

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
PARAMETER_GRID = "test2"
if PARAMETER_GRID == "test1":  # full
    NUM_VARIABLES_LIST = range(3, 21)
    EDGES_RATIOS = [0.2, 0.4, 0.6, 0.8, 1.0]
    NUM_CATEGORIES_LIST = [2, 3, 4, 5, 7, 10]
    NUM_NOISE_REGIONS_LIST = [2, 10, 30, 50, 100, 200, 500]
    DATASET_SIZES = [100000]
    SAMPLES_PER_COMBO = 2  # how many SCM draws per combo
elif PARAMETER_GRID == "test2":  # toy
    NUM_VARIABLES_LIST = range(3, 6)
    EDGES_RATIOS = [0.2, 0.4]
    NUM_CATEGORIES_LIST = [2, 3]
    NUM_NOISE_REGIONS_LIST = [2, 10]
    DATASET_SIZES = [50000]
    SAMPLES_PER_COMBO = 1
elif PARAMETER_GRID == "test3":
    NUM_VARIABLES_LIST = range(3, 7)
    EDGES_RATIOS = [0.2, 0.4, 0.6]
    NUM_CATEGORIES_LIST = [2, 3]
    NUM_NOISE_REGIONS_LIST = [2, 10, 30]
    DATASET_SIZES = [100000]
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

    all_results = []  # We'll store dictionaries summarizing each test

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

                                # <> maybe not needed
                                # Example: each variable's data is shaped [num_samples, 1].
                                # Let us flatten them into 1-D arrays for the new verification fns
                                # which often expect shape [num_samples].
                                # Also convert the index-based dictionary keys -> variable names
                                # print(data_dict)
                                flat_data_dict = {}
                                for idx, var_name in index_to_var.items():
                                    # data_dict[var_name] shape could be (num_samples, 1)
                                    arr = data_dict[var_name].ravel()
                                    flat_data_dict[var_name] = arr
                                # print(flat_data_dict)
                                # exit()

                                # --------------------------------------------------------
                                # (A) Verify single-variable distributions: P(A|C)
                                # For each variable A, let C = parents(A)
                                # --------------------------------------------------------
                                for node_idx in dag.nodes():
                                    A_name = index_to_var[node_idx]
                                    parent_idxs = list(dag.predecessors(node_idx))
                                    # Convert each parent idx to var name
                                    C_names = [index_to_var[p] for p in parent_idxs]

                                    cond_res = verify_query_estimator_conditionals(
                                        query_estimator=profiler,
                                        scm=profiler.sampler._scm,
                                        A=A_name,
                                        C=C_names,
                                        data_dict=flat_data_dict,
                                        use_multi_query=True,
                                        js_threshold=0.05,
                                        aggregation_method="mean",
                                        n_samples=5000,
                                        min_count=2,
                                    )
                                    # Store or print as needed
                                    cond_res_summary = {
                                        "test_type": "single_conditional",
                                        "A": A_name,
                                        "C": C_names,
                                        **cond_res,
                                        "N": N,
                                        "edge_ratio": edge_ratio,
                                        "hidden_prop": hidden_prop,
                                        "num_cats": num_cats,
                                        "noise_regions": noise_regions,
                                        "dataset_size": dataset_size,
                                    }
                                    all_results.append(cond_res_summary)

                                # --------------------------------------------------------
                                # (B) Verify conditional independence: A ⟂ B | C_set
                                # We'll do it for pairs (A,B) that are d-separated
                                # under some set C (toy example: check pairs that do NOT share an edge).
                                # In practice, you'd want real d-sep sets from the DAG.
                                # --------------------------------------------------------
                                node_list = list(dag.nodes())
                                for i in range(len(node_list)):
                                    for j in range(i + 1, len(node_list)):
                                        # If there's no direct edge i->j or j->i,
                                        # we attempt a simple "C = parents(i) ∪ parents(j)" check
                                        if not dag.has_edge(i, j) and not dag.has_edge(
                                            j, i
                                        ):
                                            A_name = index_to_var[i]
                                            B_name = index_to_var[j]
                                            parents_i = set(dag.predecessors(i))
                                            parents_j = set(dag.predecessors(j))
                                            C_idxs = parents_i.union(parents_j)
                                            C_names = [index_to_var[p] for p in C_idxs]

                                            # (B1) Data-based test
                                            data_ci_res = (
                                                verify_data_conditional_independence(
                                                    data_dict=flat_data_dict,
                                                    A=A_name,
                                                    B=B_name,
                                                    C_set=C_names,
                                                    alpha=0.05,
                                                    correction="BH",
                                                )
                                            )
                                            data_ci_summary = {
                                                "test_type": "data_cond_indep",
                                                "A": A_name,
                                                "B": B_name,
                                                "C": C_names,
                                                **data_ci_res,
                                                "N": N,
                                                "edge_ratio": edge_ratio,
                                                "hidden_prop": hidden_prop,
                                                "num_cats": num_cats,
                                                "noise_regions": noise_regions,
                                                "dataset_size": dataset_size,
                                            }
                                            all_results.append(data_ci_summary)

                                            # (B2) Query-estimator-based test
                                            est_ci_res = verify_query_estimator_conditional_independence(
                                                query_estimator=profiler,
                                                scm=profiler.sampler._scm,
                                                A=A_name,
                                                B=B_name,
                                                C_set=C_names,
                                                data_dict=flat_data_dict,
                                                use_multi_query=True,
                                                js_threshold=0.05,
                                                aggregation_method="mean",
                                                n_samples=5000,
                                            )
                                            est_ci_summary = {
                                                "test_type": "est_cond_indep",
                                                "A": A_name,
                                                "B": B_name,
                                                "C": C_names,
                                                **est_ci_res,
                                                "N": N,
                                                "edge_ratio": edge_ratio,
                                                "hidden_prop": hidden_prop,
                                                "num_cats": num_cats,
                                                "noise_regions": noise_regions,
                                                "dataset_size": dataset_size,
                                            }
                                            all_results.append(est_ci_summary)

    # Convert `all_results` to a DataFrame or do some aggregated analysis
    results_df = pd.DataFrame(all_results)
    print("\n---- Summary of Conditional Verification Results (first 5 rows) ----")
    print(results_df.head())

    # Save final summary to CSV if desired
    results_df.to_csv("conditional_verification_summary.csv", index=False)


if __name__ == "__main__":
    run_conditional_verifications()
