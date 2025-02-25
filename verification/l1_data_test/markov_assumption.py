"""
Checks whether all d-separations in a DAG imply conditional independences in data.
"""

import networkx as nx
import pandas as pd
import numpy as np

from l1_data_utils import list_all_cond_indep_tests
from dseparation import test_d_separations
from independence_cmi import compute_CMI_cond_indep_tests


def check_markov_assumption(
    causal_graph: nx.DiGraph,
    df_data: pd.DataFrame,
    variables_to_ignore=[],
    max_nb_conditional_vars=2,
    confidence_level=0.95,
    validity_criterion="koehler",
    continuous_variables_list=[],
    statistic_args={"k": 5},  # number of neighboors for knn method, default 5
    test_args={
        "k_perm": 10,  # permutation nearest neigbhors, default 10
        "n_trials": 1000,  # number of trials for estimating p-value, default 1000
        "subsample_size": None,  # not subsampled dataset, default None
        "n_jobs": 2,
    },  # number of parallel processes for ci testing, default 2
):
    """Check if all the d-separations in the causal graph imply conditional independences in the data.
       Conditional independence tests (with at most max_nb_conditional_vars conditioned variables) are performed using
       the pearson's chi2 squared test for discrete variables and conditional mutual information based tests for continuous and mixed variables.

    Parameters
    ----------
    causal_graph : networkx.DiGraph
        a networkx DAG corresponding to the causal graph specification
    df_data : pandas.DataFrame
        dataframe with one row per observation and variable names as columns
    variables_to_ignore: list of str
        a list of varaibles names for which the independence tests between them are not performed. Defaults to [].
    max_nb_conditional_vars : int
        maximum number of of variables to condition on for the independence test. Defaults to 2.
    confidence_level: float
        confidence level (between 0 and 1) applied to the cond. indp. tests to reject H0, by default 0.95
    validity_criterion (str, optional): the chosen criterion to assess wether the pearson's chi2 squared test result is reliable. Defaults to 'koehler'.
            If the criterion is not satisfied, the variables are considered dependent by default.
            This attribute can take the following values {'cochran', 'yarnold', 'koehler'}.
    continuous_variables_list : list of string
        list containing the names of the continuous variables in df_data, by default []
    statistic_args : dict
        dictionary containing the optional parameters to compute the statistic of the CMI test, by default {'k': 5}
    test_args : dict
        dictionary containing the optional parameters to compute the p-value of the CMI test, by default {'k_perm': 10, 'n_trials': 1000, 'subsample_size': None, 'n_jobs': 2}

    Returns
    -------
    pandas.DataFrame
        dataframe with the result of the independence test per row
        variable_1, variable_2 : name of the independence test variables
        cond_var_1, ..., cond_var_n : name of the variables on which we are conditionning, can be None
        d_separated : True if `variable_1` and `variable_2` are d-separated by cond_var_1, cond_var_2, cond_var_3 in the graph causal_graph
        p_value : of the independence test between `variable_1` and `variable_2` and conditionning on `cond_var_*`
        is_independent : decision based on the independence test. True if (p_value>=1 - confidence_level), False otherwise
        test_respected_in_graph : True if `is_independent` & `d_separated`, False otherwise
    """
    data = df_data.copy()

    # list all the possible cond. indep. tests
    df_test_list = list_all_cond_indep_tests(
        data, max_nb_conditional_vars=max_nb_conditional_vars
    )

    # check for d-separations
    df_test_list = test_d_separations(
        df_test_list, causal_graph, max_nb_conditional_vars=max_nb_conditional_vars
    )
    # TODO: if none of the combinations are d-separated then you need to just return without any tests, nothing to check here!
    # keep only d-separated variables
    df_test_list = df_test_list[df_test_list["d_separated"] == True]
    # remove ignored variables
    df_test_list = df_test_list[
        ~(
            df_test_list["variable_1"].isin(variables_to_ignore)
            & df_test_list["variable_2"].isin(variables_to_ignore)
        )
    ]
    # compute cond. indep. tests
    df_test_results = compute_CMI_cond_indep_tests(
        data,
        df_test_list,
        max_nb_conditional_vars=max_nb_conditional_vars,
        confidence_level=confidence_level,
        validity_criterion=validity_criterion,
        continuous_variables_list=continuous_variables_list,
        statistic_args=statistic_args,
        test_args=test_args,
    )
    # Compare d-sep. and cond. indep. tests
    if "is_independent" in df_test_results:
        df_test_results["is_independent"] = df_test_results["is_independent"].astype(
            bool
        )
        df_test_results["test_respected_in_graph"] = ~(
            df_test_results["d_separated"] & ~df_test_results["is_independent"]
        )
        # Define a threshold for expected false positives
        false_positive_threshold = df_test_results["expected_false_positives"].astype(
            float
        )
        # Count actual p-values that pass AND satisfy the Koehler criterion
        valid_independence_count = df_test_results["count_pvals_pass_with_crit"]
        # Define a threshold that accounts for expected false positives
        # adjusted_threshold = false_positive_threshold + 1  # Adding 1 to be conservative
        # Bayesian correction
        adjusted_threshold = np.ceil(
            false_positive_threshold + np.sqrt(false_positive_threshold)
        )

        # The test is "respected" if:
        # - d_separation implies independence, and we have sufficient valid independence tests
        # - Or d_separation does not imply independence
        df_test_results["test_respected_in_graph_soft"] = ~(
            df_test_results["d_separated"]
            & (
                valid_independence_count < adjusted_threshold
            )  # dependence on tests that pass the threshold
        )

    else:
        # None of the combinations are d-separated
        df_test_results["test_respected_in_graph"] = None
        df_test_results["test_respected_in_graph_soft"] = None
    return df_test_results
