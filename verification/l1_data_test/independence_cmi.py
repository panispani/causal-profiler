"""
Functions for CMI-based (conditional) independence testing via PyCIT for 
continuous or mixed data.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

# you shall not need this because discrete
# from pycit import itest, citest

from independence_chi2 import p_val_indep_cond_chi2


def compute_CMI_cond_indep_tests(
    df_data: pd.DataFrame,
    df_test_results: pd.DataFrame,
    max_nb_conditional_vars=2,
    confidence_level=0.95,
    validity_criterion="koehler",
    continuous_variables_list=[],
    statistic_args={"k": 5},  # number of neighboors for knn method, default 5
    test_args={
        "k_perm": 10,  # permutation nearest neigbhors, default 10
        "n_trials": 1000,  # number of trials for estimating p-value, default 1000
        "subsample_size": None,  # not subsampleped dataset, default None
        "n_jobs": 2,
    },  # number of parallel processes for ci testing, default 1
):
    """Compute the conditional independence tests specified in the dataframe df_test_results using the data in df_data.
    The cond. indep. tests used are based on Conditional Mutual Information estimated with k-nn methods, see https://github.com/syanga/pycit/tree/master.

    Parameters
    ----------
    df_data : pd.DataFrame
        dataframe with one row per observation and variable names as columns
    df_test_results : pd.DataFrame
        dataframe with the independent test to compute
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
        dataframe with the d-separation results
        variable_1, variable_2 : name of the independence test variables
        cond_var_1, ..., cond_var_n : name of the variables on which to condition, can be None
        d_separated : True if `variable_1` and `variable_2` are d-separated by cond_var_1, cond_var_2, cond_var_3 in the graph causal_graph
        p_value : of the independence test between `variable_1` and `variable_2` and conditionning on `cond_var_*`
        is_independent : decision based on the independence test True if (p_value >= 1 - confidence_level), False otherwise
    """
    cond_vars_columns_list = [
        "cond_var_" + str(i) for i in range(1, max_nb_conditional_vars + 1)
    ]
    # Sometimes this loop isn't entered, so we insert some columns manually to not break summary code in eval
    df_test_results["criterion_verified"] = pd.NA
    df_test_results["count_pvals_pass"] = pd.NA
    df_test_results["count_crits_true"] = pd.NA
    df_test_results["nb_tests_run"] = pd.NA
    df_test_results["expected_false_positives"] = pd.NA
    df_test_results["count_pvals_pass_with_crit"] = pd.NA

    # fill the `is_independent` column per row
    for index, row in tqdm(
        df_test_results.iterrows(), total=df_test_results.shape[0]
    ):  # df_test_results.iterrows():
        # retrieve the conditioned variables' name
        conditional_var = row[cond_vars_columns_list].dropna().values
        # cond. indep. test or simple indep. test
        if len(conditional_var) > 0:
            # chose continuous or mixed CMI test
            if set([row["variable_1"], row["variable_2"], *conditional_var]).issubset(
                continuous_variables_list
            ):
                # only continuous variables -> continuous CMI
                test_args["statistic"] = "ksg_cmi"
                p_val = citest(
                    df_data[row["variable_1"]].to_numpy(),
                    df_data[row["variable_2"]].to_numpy(),
                    df_data[[*conditional_var]].to_numpy(),
                    statistic_args=statistic_args,
                    test_args=test_args,
                )
                crit = True
                p_vals = None
                crits = None
            elif (
                len(
                    set(
                        [row["variable_1"], row["variable_2"], *conditional_var]
                    ).intersection(set(continuous_variables_list))
                )
                == 0
            ):
                # only discrete variables -> combination of Chi2 indep tests
                p_val, crit, p_vals, crits = p_val_indep_cond_chi2(
                    df_data[[row["variable_1"], row["variable_2"], *conditional_var]],
                    row["variable_1"],
                    row["variable_2"],
                    [*conditional_var],
                    prob_threshold=1 - confidence_level,
                    validity_criterion=validity_criterion,
                )
            else:
                # mix of continuous and discrete variables -> mixed CMI
                test_args["statistic"] = "mixed_cmi"
                p_val = citest(
                    df_data[row["variable_1"]].to_numpy(),
                    df_data[row["variable_2"]].to_numpy(),
                    df_data[[*conditional_var]].to_numpy(),
                    statistic_args=statistic_args,
                    test_args=test_args,
                )
                crit = True
                p_vals = None
                crits = None
        else:
            # print("no cond")
            # chose continuous or mixed CMI test
            if (row["variable_1"] in continuous_variables_list) & (
                row["variable_2"] in continuous_variables_list
            ):
                test_args["statistic"] = "ksg_mi"
                p_val = itest(
                    df_data[row["variable_1"]].to_numpy(),
                    df_data[row["variable_2"]].to_numpy(),
                    statistic_args=statistic_args,
                    test_args=test_args,
                )
                crit = True
                p_vals = None
                crits = None
            elif (
                len(
                    set(
                        [row["variable_1"], row["variable_2"], *conditional_var]
                    ).intersection(set(continuous_variables_list))
                )
                == 0
            ):
                # only discrete variables -> combination of Chi2 indep tests
                p_val, crit, p_vals, crits = p_val_indep_cond_chi2(
                    df_data[[row["variable_1"], row["variable_2"], *conditional_var]],
                    row["variable_1"],
                    row["variable_2"],
                    [*conditional_var],
                    prob_threshold=1 - confidence_level,
                    validity_criterion=validity_criterion,
                )
            else:
                test_args["statistic"] = "mixed_mi"
                p_val = itest(
                    df_data[row["variable_1"]].to_numpy(),
                    df_data[row["variable_2"]].to_numpy(),
                    statistic_args=statistic_args,
                    test_args=test_args,
                )
                crit = True
                p_vals = None
                crits = None

        # set new columns if p_vals and crits exist
        if p_vals is not None and crits is not None:
            df_test_results.loc[index, "count_pvals_pass"] = sum(
                pv >= 1 - confidence_level for pv in p_vals
            )
            # count_pvals_pass_with_crit/count_crits_true
            df_test_results.loc[index, "count_pvals_pass_with_crit"] = sum(
                pv >= 1 - confidence_level and crit for pv, crit in zip(p_vals, crits)
            )
            df_test_results.loc[index, "count_crits_true"] = sum(crits)
            df_test_results.loc[index, "nb_tests_run"] = len(p_vals)
            df_test_results.loc[index, "expected_false_positives"] = sum(crits) * (
                1 - confidence_level
            )

        df_test_results.loc[index, "p_value"] = p_val
        df_test_results.loc[index, "criterion_verified"] = crit
        # compare to confidence level
        if p_val >= 1 - confidence_level:
            df_test_results.loc[index, "is_independent"] = True
        else:
            df_test_results.loc[index, "is_independent"] = False
    # replace NaN by None
    df_test_results = df_test_results.replace(np.nan, None)
    return df_test_results
