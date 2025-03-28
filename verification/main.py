import argparse
import os
import sys
import random
import time
import pandas as pd
import numpy as np
import torch
import networkx as nx
from itertools import combinations

current_dir = os.path.dirname(os.path.realpath(__file__))
# Get the root directory of the project
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, "src"))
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

# Verification functions
from verify_query_estimator_conditionals import verify_query_estimator_conditionals
from verify_query_estimator_ci import verify_query_estimator_conditional_independence
from verify_data_ci import verify_data_conditional_independence
from verify_structural_counterfactual_axioms import (
    verify_structural_counterfactual_axioms,
)
from verify_do_calculus import verify_do_calculus

######################################################
# Parameter grids
######################################################

PARAMETER_GRIDS = {
    "test1": {
        "NUM_VARIABLES_LIST": range(3, 21),
        "EDGES_RATIOS": [0.2, 0.4, 0.6, 0.8, 1.0],
        "NUM_CATEGORIES_LIST": [2, 3, 4, 5, 7, 10],
        "NUM_NOISE_REGIONS_LIST": [2, 10, 30, 50, 100, 200, 500],
        "DATASET_SIZES": [100000],
        "SAMPLES_PER_COMBO": 2,
    },
    "test2": {
        "NUM_VARIABLES_LIST": range(3, 6),
        "EDGES_RATIOS": [0.2, 0.4],
        "NUM_CATEGORIES_LIST": [2, 3],
        "NUM_NOISE_REGIONS_LIST": [2, 10],
        "DATASET_SIZES": [5],
        "SAMPLES_PER_COMBO": 1,
    },
    "test3": {
        "NUM_VARIABLES_LIST": range(3, 7),
        "EDGES_RATIOS": [0.2, 0.4, 0.6],
        "NUM_CATEGORIES_LIST": [2, 3],
        "NUM_NOISE_REGIONS_LIST": [2, 10, 30],
        "DATASET_SIZES": [100000],
        "SAMPLES_PER_COMBO": 1,
    },
    "test4": {
        "NUM_VARIABLES_LIST": range(3, 8),
        "EDGES_RATIOS": [0.2, 0.4, 0.8, 1.0],
        "NUM_CATEGORIES_LIST": [2, 3, 4, 5],
        "NUM_NOISE_REGIONS_LIST": [2, 10, 100, 200, 500],
        "DATASET_SIZES": [100000],
        "SAMPLES_PER_COMBO": 10,
    },
    "toy": {
        "NUM_VARIABLES_LIST": range(3, 4),
        "EDGES_RATIOS": [0.1, 0.2, 0.3, 0.4, 0.5],
        "NUM_CATEGORIES_LIST": [3],
        "NUM_NOISE_REGIONS_LIST": [3],
        "DATASET_SIZES": [5000],
        "SAMPLES_PER_COMBO": 1,
    },
    "toy2": {
        "NUM_VARIABLES_LIST": [4],
        "EDGES_RATIOS": [0.1],
        "NUM_CATEGORIES_LIST": [2],
        "NUM_NOISE_REGIONS_LIST": [3],
        "DATASET_SIZES": [10000],
        "SAMPLES_PER_COMBO": 1,
    },
    "test5": {
        "NUM_VARIABLES_LIST": [3, 5, 10],
        "EDGES_RATIOS": [0.1, 0.5, 0.7],
        "NUM_CATEGORIES_LIST": [2, 5, 7],
        "NUM_NOISE_REGIONS_LIST": [3, 5, 10],
        "DATASET_SIZES": [50000],
        "SAMPLES_PER_COMBO": 5,
    },
    "test6": {
        "NUM_VARIABLES_LIST": [4, 5],
        "EDGES_RATIOS": [0.1, 0.4],
        "NUM_CATEGORIES_LIST": [5],
        "NUM_NOISE_REGIONS_LIST": [100],
        "DATASET_SIZES": [50000],
        "SAMPLES_PER_COMBO": 5,
    },
}

# Default configuration
DEFAULT_GRID_NAME = "toy"
PROP_HIDDEN_LIST = [0.0]
DEFAULT_SEED = 43

######################################################
# Utility functions
######################################################


def configure_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_dataframe(df, output_dir, filename):
    """Append new records to a CSV file to avoid losing data if the script crashes."""
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, filename)

    # Save in "append" mode if the file exists, without headers
    if os.path.exists(file_path):
        df.to_csv(file_path, mode="a", header=False, index=False)
    else:
        df.to_csv(file_path, index=False)


######################################################
# Main
######################################################


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parameter-grid",
        choices=PARAMETER_GRIDS.keys(),
        default=DEFAULT_GRID_NAME,
        help="Which parameter grid to use.",
    )
    parser.add_argument(
        "--verifications-to-run",
        nargs="+",
        default=[
            "l1_estimator_conditionals",
            "l1_data_ci",
            "l1_estimator_ci",
            "l3_structural_counterfactual_axioms",
            "l2_do_calculus",
        ],
        help="List of verifications to run, e.g. l1_estimator_conditionals l1_data_ci l1_estimator_ci l2_do_calculus l3_structural_counterfactual_axioms",
    )
    parser.add_argument(
        "--output-dir", default=".", help="Directory where CSV results are saved."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    args = parser.parse_args()

    # Log arguments
    print("Running with arguments:", args)

    # Configure seeds
    configure_seed(args.seed)

    # Retrieve parameter grid
    grid_params = PARAMETER_GRIDS[args.parameter_grid]
    num_vars_list = grid_params["NUM_VARIABLES_LIST"]
    edges_ratios = grid_params["EDGES_RATIOS"]
    num_categories_list = grid_params["NUM_CATEGORIES_LIST"]
    num_noise_regions_list = grid_params["NUM_NOISE_REGIONS_LIST"]
    dataset_sizes = grid_params["DATASET_SIZES"]
    samples_per_combo = grid_params["SAMPLES_PER_COMBO"]

    # Accumulators
    # for verify_query_estimator_conditionals(A|C)
    l1_estimator_conditionals_records = []
    # for verify_data_conditional_independence(A,B|C)
    l1_data_ci_records = []
    # for verify_query_estimator_conditional_independence(A,B|C)
    l1_estimator_ci_records = []
    # for verify_structural_counterfactual_axioms(SCM)
    l3_structural_counterfactual_axioms_records = []
    # for verify_do_calculus
    l2_do_calculus_records = []

    # Timers
    conditional_time_total = 0.0
    conditional_count = 0
    data_ci_time_total = 0.0
    data_ci_count = 0
    est_ci_time_total = 0.0
    est_ci_count = 0
    counterfactual_axioms_time_total = 0.0
    counterfactual_axioms_count = 0
    do_calculus_time_total = 0.0
    do_calculus_count = 0

    # Orchestrate
    for N in num_vars_list:
        for edge_ratio in edges_ratios:
            for hidden_prop in PROP_HIDDEN_LIST:
                for num_cats in num_categories_list:
                    for noise_regions in num_noise_regions_list:
                        for dataset_size in dataset_sizes:
                            print(
                                f"\n--- PARAMS: N={N}, "
                                f"Edge Ratio={edge_ratio}, "
                                f"Hidden Prop={hidden_prop}, "
                                f"Num Cats={num_cats}, "
                                f"Noise Regions={noise_regions}, "
                                f"Data Size={dataset_size} ---"
                            )

                            # Build space-of-interest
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

                            profiler = CausalProfiler(
                                space_of_interest=space,
                                metric=ErrorMetric.L2,
                                return_adjacency_matrix=False,
                            )

                            for _ in range(samples_per_combo):
                                # Generate data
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

                                var_names = [index_to_var[i] for i in dag.nodes()]
                                var_to_index = {
                                    vname: i for i, vname in enumerate(var_names)
                                }

                                ##########################################
                                # (A) Single conditionals: P(A|C)
                                # Verify single-variable distributions P(A|C)
                                # For each variable A, pick all subsets C of size 1..3
                                # from the other variables in the DAG.
                                ##########################################
                                if (
                                    "l1_estimator_conditionals"
                                    in args.verifications_to_run
                                ):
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
                                            conditional_time_total += (
                                                end_time - start_time
                                            )
                                            conditional_count += 1
                                            # TODO: Simplify record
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
                                            save_dataframe(
                                                pd.DataFrame([rec]),
                                                args.output_dir,
                                                "l1_single_conditionals_results.csv",
                                            )
                                            l1_estimator_conditionals_records.append(
                                                rec
                                            )

                                ##########################################
                                # (B & C) Conditional Independence: (A,B | C)
                                ##########################################
                                if ("l1_data_ci" in args.verifications_to_run) or (
                                    "l1_estimator_ci" in args.verifications_to_run
                                ):
                                    for i in range(len(var_names)):
                                        for j in range(i + 1, len(var_names)):
                                            # The set of all other variables (besides A,B)
                                            A_name = var_names[i]
                                            B_name = var_names[j]
                                            others = [
                                                v
                                                for v in var_names
                                                if v not in (A_name, B_name)
                                            ]
                                            # Generate combos of size 1..3
                                            c_sets = []
                                            for r in [1, 2, 3]:
                                                for combo in combinations(others, r):
                                                    c_sets.append(list(combo))

                                            for C_names in c_sets:
                                                A_idx = var_to_index[A_name]
                                                B_idx = var_to_index[B_name]
                                                C_idxs = [
                                                    var_to_index[c] for c in C_names
                                                ]

                                                # Check d-separation
                                                if not nx.d_separated(
                                                    dag,
                                                    {A_idx},
                                                    {B_idx},
                                                    set(C_idxs),
                                                ):
                                                    # Skip if not d-separated
                                                    continue

                                                ##########################################################
                                                # (B) Data-based CI
                                                # Verify conditional independence: A ⟂ B | C_set
                                                # For each pair (A,B), pick C combos of size 1..3 from the rest.
                                                # Skip if DAG does not show that A,B are d-separated by C.
                                                ##########################################################
                                                if (
                                                    "l1_data_ci"
                                                    in args.verifications_to_run
                                                ):
                                                    start_time = time.time()
                                                    data_ci_res = verify_data_conditional_independence(
                                                        data_dict=data_dict,
                                                        A=A_name,
                                                        B=B_name,
                                                        C_set=C_names,
                                                        alpha=0.05,
                                                        correction="BH",
                                                    )
                                                    end_time = time.time()
                                                    data_ci_time_total += (
                                                        end_time - start_time
                                                    )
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
                                                    save_dataframe(
                                                        pd.DataFrame([data_ci_rec]),
                                                        args.output_dir,
                                                        "l1_data_ci_results.csv",
                                                    )
                                                    l1_data_ci_records.append(
                                                        data_ci_rec
                                                    )

                                                ##########################################################
                                                # (C) Estimator-based CI
                                                # Check distance of P(A, B | C) and P(A | C) * P(B | C) using JS divergence
                                                # For A, B that are d-separated by C
                                                ##########################################################
                                                if (
                                                    "l1_estimator_ci"
                                                    in args.verifications_to_run
                                                ):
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
                                                    est_ci_time_total += (
                                                        end_time - start_time
                                                    )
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
                                                    save_dataframe(
                                                        pd.DataFrame([est_ci_rec]),
                                                        args.output_dir,
                                                        "l1_estimator_ci_results.csv",
                                                    )
                                                    l1_estimator_ci_records.append(
                                                        est_ci_rec
                                                    )

                                ##########################################
                                # L3 Structural Counterfactual Axioms
                                ##########################################
                                if (
                                    "l3_structural_counterfactual_axioms"
                                    in args.verifications_to_run
                                ):
                                    start_time = time.time()
                                    axioms_res = (
                                        verify_structural_counterfactual_axioms(
                                            scm=profiler.sampler._scm,
                                        )
                                    )
                                    end_time = time.time()
                                    counterfactual_axioms_time_total += (
                                        end_time - start_time
                                    )
                                    counterfactual_axioms_count += 1

                                    axioms_rec = {
                                        "composition_success_rate": axioms_res[
                                            "composition_success_rate"
                                        ],
                                        "effectiveness_success_rate": axioms_res[
                                            "effectiveness_success_rate"
                                        ],
                                        "reversibility_success_rate": axioms_res[
                                            "reversibility_success_rate"
                                        ],
                                    }
                                    save_dataframe(
                                        pd.DataFrame([axioms_rec]),
                                        args.output_dir,
                                        "l3_structural_counterfactual_axioms_results.csv",
                                    )
                                    l3_structural_counterfactual_axioms_records.append(
                                        axioms_rec
                                    )

                                ##########################################
                                # L2 Do-Calculus
                                ##########################################
                                if "l2_do_calculus" in args.verifications_to_run:
                                    # For each set of variables Y, Z, X, W
                                    # We need at least 4 variables for a reasonable test
                                    if len(var_names) >= 4:
                                        # Get unique combinations of 4 variables
                                        variable_combos = []
                                        for i in range(len(var_names)):
                                            for j in range(len(var_names)):
                                                if j != i:
                                                    for k in range(len(var_names)):
                                                        if k != i and k != j:
                                                            for m in range(
                                                                len(var_names)
                                                            ):
                                                                if (
                                                                    m != i
                                                                    and m != j
                                                                    and m != k
                                                                ):
                                                                    variable_combos.append(
                                                                        (i, j, k, m)
                                                                    )

                                        # Sample a few combinations to avoid excessive computation
                                        # max_combos = 10
                                        # if len(variable_combos) > max_combos:
                                        #     random.shuffle(variable_combos)
                                        #     variable_combos = variable_combos[
                                        #         :max_combos
                                        #     ]

                                        for i, j, k, m in variable_combos:
                                            Y = var_names[i]  # Target variable
                                            Z = [
                                                var_names[j]
                                            ]  # Variable to condition/intervene on
                                            X = [var_names[k]]  # Intervention variable
                                            W = [
                                                var_names[m]
                                            ]  # Additional conditioning variable

                                            start_time = time.time()
                                            do_calculus_res = verify_do_calculus(
                                                query_estimator=profiler.sampler.query_estimator,
                                                scm=profiler.sampler._scm,
                                                Y=Y,
                                                Z=Z,
                                                X=X,
                                                W=W,
                                                data_dict=data_dict,
                                                alpha=0.05,
                                                correction="BH",
                                                n_samples=10000,
                                                chi2_sample_size=100000,
                                            )
                                            end_time = time.time()
                                            do_calculus_time_total += (
                                                end_time - start_time
                                            )
                                            do_calculus_count += 1

                                            # Extract key information for recording
                                            do_calculus_rec = {
                                                "variables_Y": Y,
                                                "variables_Z": str(Z),
                                                "variables_X": str(X),
                                                "variables_W": str(W),
                                                "rule1_d_separation": (
                                                    do_calculus_res["rule1_results"][
                                                        "d_separation_holds"
                                                    ]
                                                    if do_calculus_res["rule1_results"][
                                                        "d_separation_holds"
                                                    ]
                                                    is not None
                                                    else False
                                                ),
                                                "rule2_d_separation": (
                                                    do_calculus_res["rule2_results"][
                                                        "d_separation_holds"
                                                    ]
                                                    if do_calculus_res["rule2_results"][
                                                        "d_separation_holds"
                                                    ]
                                                    is not None
                                                    else False
                                                ),
                                                "rule3_d_separation": (
                                                    do_calculus_res["rule3_results"][
                                                        "d_separation_holds"
                                                    ]
                                                    if do_calculus_res["rule3_results"][
                                                        "d_separation_holds"
                                                    ]
                                                    is not None
                                                    else False
                                                ),
                                            }

                                            # Only include statistical test results if d-separation holds
                                            if do_calculus_res["rule1_results"][
                                                "d_separation_holds"
                                            ]:
                                                indep = do_calculus_res[
                                                    "rule1_results"
                                                ].get("independence_accepted")
                                                rej_rate = do_calculus_res[
                                                    "rule1_results"
                                                ].get("rejection_rate")
                                                do_calculus_rec.update(
                                                    {
                                                        "rule1_independence": (
                                                            indep
                                                            if indep is not None
                                                            else False
                                                        ),
                                                        "rule1_rejection_rate": (
                                                            rej_rate
                                                            if rej_rate is not None
                                                            else 1.0
                                                        ),
                                                    }
                                                )

                                            if do_calculus_res["rule2_results"][
                                                "d_separation_holds"
                                            ]:
                                                indep = do_calculus_res[
                                                    "rule2_results"
                                                ].get("independence_accepted")
                                                rej_rate = do_calculus_res[
                                                    "rule2_results"
                                                ].get("rejection_rate")
                                                do_calculus_rec.update(
                                                    {
                                                        "rule2_independence": (
                                                            indep
                                                            if indep is not None
                                                            else False
                                                        ),
                                                        "rule2_rejection_rate": (
                                                            rej_rate
                                                            if rej_rate is not None
                                                            else 1.0
                                                        ),
                                                    }
                                                )

                                            if do_calculus_res["rule3_results"][
                                                "d_separation_holds"
                                            ]:
                                                indep = do_calculus_res[
                                                    "rule3_results"
                                                ].get("independence_accepted")
                                                rej_rate = do_calculus_res[
                                                    "rule3_results"
                                                ].get("rejection_rate")
                                                do_calculus_rec.update(
                                                    {
                                                        "rule3_independence": (
                                                            indep
                                                            if indep is not None
                                                            else False
                                                        ),
                                                        "rule3_rejection_rate": (
                                                            rej_rate
                                                            if rej_rate is not None
                                                            else 1.0
                                                        ),
                                                    }
                                                )

                                            # Only append if at least one d-separation holds
                                            if (
                                                do_calculus_rec["rule1_d_separation"]
                                                or do_calculus_rec["rule2_d_separation"]
                                                or do_calculus_rec["rule3_d_separation"]
                                            ):
                                                save_dataframe(
                                                    pd.DataFrame([do_calculus_rec]),
                                                    args.output_dir,
                                                    "l2_do_calculus_results.csv",
                                                )
                                                l2_do_calculus_records.append(
                                                    do_calculus_rec
                                                )

    ##########################################
    # Print timing info
    ##########################################
    if conditional_count > 0:
        print(
            f"verify_query_estimator_conditionals: total={conditional_time_total:.2f}s, "
            f"avg={conditional_time_total/conditional_count:.4f}s"
        )
    if data_ci_count > 0:
        print(
            f"verify_data_conditional_independence: total={data_ci_time_total:.2f}s, "
            f"avg={data_ci_time_total/data_ci_count:.4f}s"
        )
    if est_ci_count > 0:
        print(
            f"verify_query_estimator_conditional_independence: total={est_ci_time_total:.2f}s, "
            f"avg={est_ci_time_total/est_ci_count:.4f}s"
        )
    if counterfactual_axioms_count > 0:
        print(
            f"verify_structural_counterfactual_axioms: total={counterfactual_axioms_time_total:.2f}s, "
            f"avg={counterfactual_axioms_time_total/counterfactual_axioms_count:.4f}s"
        )
    if do_calculus_count > 0:
        print(
            f"verify_do_calculus: total={do_calculus_time_total:.2f}s, "
            f"avg={do_calculus_time_total/do_calculus_count:.4f}s"
        )

    ##########################################
    # High-level summarization (for debug)
    ##########################################
    def print_positive_percentage(df, column, title):
        if column in df.columns and not df.empty:
            if df[column].dtype == bool:  # Handle boolean columns
                counts = df[column].value_counts(normalize=True) * 100
                true_percentage = counts.get(True, 0)
                print(f"{title}: True is {true_percentage:.2f}%")
            elif df[column].dtype in [float, int]:  # Handle numerical columns
                mean_percentage = df[column].mean() * 100  # Scale to percentage
                print(f"{title}: {mean_percentage:.2f}%")

    # TODO: this is unnecessary and uses lots of memory
    l1_single_cond_df = pd.DataFrame(l1_estimator_conditionals_records)
    l1_data_ci_df = pd.DataFrame(l1_data_ci_records)
    l1_estimator_ci_df = pd.DataFrame(l1_estimator_ci_records)
    l3_axioms_df = pd.DataFrame(l3_structural_counterfactual_axioms_records)
    l2_do_calculus_df = pd.DataFrame(l2_do_calculus_records)

    print_positive_percentage(
        l1_single_cond_df, "agreement_accepted", "Agreement Accepted (A|C)"
    )
    print_positive_percentage(
        l1_data_ci_df, "independence_accepted", "Independence Accepted (Data)"
    )
    print_positive_percentage(
        l1_estimator_ci_df, "independence_accepted", "Independence Accepted (Estimator)"
    )

    # Calculate overall do-calculus success rates
    if not l2_do_calculus_df.empty:
        rule1_tests = l2_do_calculus_df["rule1_d_separation"].sum()
        rule2_tests = l2_do_calculus_df["rule2_d_separation"].sum()
        rule3_tests = l2_do_calculus_df["rule3_d_separation"].sum()

        rule1_successes = 0
        rule2_successes = 0
        rule3_successes = 0

        if rule1_tests > 0 and "rule1_independence" in l2_do_calculus_df.columns:
            # Handle both boolean and numeric types
            if l2_do_calculus_df["rule1_independence"].dtype == bool:
                rule1_successes = l2_do_calculus_df["rule1_independence"].sum()
            else:
                rule1_successes = (
                    l2_do_calculus_df["rule1_independence"] == True
                ).sum()

            if rule1_tests > 0:
                print(
                    f"Do-Calculus Rule 1: {rule1_successes}/{rule1_tests} tests passed ({100*rule1_successes/rule1_tests:.2f}%)"
                )

        if rule2_tests > 0 and "rule2_independence" in l2_do_calculus_df.columns:
            # Handle both boolean and numeric types
            if l2_do_calculus_df["rule2_independence"].dtype == bool:
                rule2_successes = l2_do_calculus_df["rule2_independence"].sum()
            else:
                rule2_successes = (
                    l2_do_calculus_df["rule2_independence"] == True
                ).sum()

            if rule2_tests > 0:
                print(
                    f"Do-Calculus Rule 2: {rule2_successes}/{rule2_tests} tests passed ({100*rule2_successes/rule2_tests:.2f}%)"
                )

        if rule3_tests > 0 and "rule3_independence" in l2_do_calculus_df.columns:
            # Handle both boolean and numeric types
            if l2_do_calculus_df["rule3_independence"].dtype == bool:
                rule3_successes = l2_do_calculus_df["rule3_independence"].sum()
            else:
                rule3_successes = (
                    l2_do_calculus_df["rule3_independence"] == True
                ).sum()

            if rule3_tests > 0:
                print(
                    f"Do-Calculus Rule 3: {rule3_successes}/{rule3_tests} tests passed ({100*rule3_successes/rule3_tests:.2f}%)"
                )

    print_positive_percentage(
        l3_axioms_df, "composition_success_rate", "Composition Success Rate"
    )
    print_positive_percentage(
        l3_axioms_df, "effectiveness_success_rate", "Effectiveness Success Rate"
    )
    print_positive_percentage(
        l3_axioms_df, "reversibility_success_rate", "Reversibility Success Rate"
    )
    print("Done!")


if __name__ == "__main__":
    main()
