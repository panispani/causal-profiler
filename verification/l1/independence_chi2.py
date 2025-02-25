"""
Functions for Chi2-based (conditional) independence testing for discrete variables.
"""

import numpy as np
import pandas as pd
import scipy.stats


def test_indep_cond_chi2(
    dataset: pd.DataFrame,
    var_1: str,
    var_2: str,
    cond_set: list,
    prob_threshold=0.05,
    to_print=False,
    validity_criterion="koehler",
):
    """Test wether two variables are independent conditionally to a set of other variables by testing,
    using the pearson's chi2 squared test. If these two variables are independent for each values taken by the conditionning set,
    they are considered conditionally independent to the set cond_set.
    Can only be applied to discrete variables.

    Args:
        dataset (pd.DataFrame): the dataset containing the samples
        var_1 (str): the first variable
        var_2 (str): the second varaible
        cond_set (list): the set of variables to condition on
        prob_threshold (float, optional): the value of alpha to reject the null hypothesis H0. Defaults to 0.05.
        to_print (boolean, optional): wether to print the result of the test. Defaults to False.
        validity_criterion (str, optional): the chosen criterion to assess wether the pearson's chi2 squared test result is reliable. Defaults to 'koehler'.
            If the criterion is not satisfied, the variables are considered dependent by default.
            This attribute can take the following values {'cochran', 'yarnold', 'koehler'}.

    Returns:
        pd.DataFrame: table containing the results of all the chi2 square tests performed
    """
    # print(f"variables at play ({var_1}, {var_2}) | {cond_set}")
    vars_indep = True
    # pure independence test
    if len(cond_set) == 0:
        var_1_vs_var_2 = pd.crosstab(dataset[var_1], dataset[var_2])
        # assess if the result of the test can be trusted
        criterion = True
        var_1_vs_var_2_criterion = var_1_vs_var_2.copy()
        var_1_vs_var_2_criterion_count = var_1_vs_var_2_criterion.copy()
        var_1_vs_var_2_criterion_count[var_1_vs_var_2_criterion_count < 5] = 0
        var_1_vs_var_2_criterion_count[var_1_vs_var_2_criterion_count >= 5] = 1
        if validity_criterion == "cochran":
            # check if Cochran criterion is verified
            if (
                (var_1_vs_var_2_criterion == 0).any().any()
            ):  # there exist a cathegory without sample
                # print("missing categ")
                criterion = False
            if (
                var_1_vs_var_2_criterion_count.sum().sum()
                / (
                    var_1_vs_var_2_criterion_count.shape[0]
                    * var_1_vs_var_2_criterion_count.shape[1]
                )
                <= 0.8
            ):  # not 80% of the cathegories have at least 5 realizations
                # print("missing 80%")
                criterion = False
        if validity_criterion == "yarnold":
            # check if Yarnold criterion is verified
            criterion = True
            if (
                (
                    var_1_vs_var_2_criterion
                    < 5
                    * var_1_vs_var_2_criterion_count.sum().sum()
                    / (
                        var_1_vs_var_2_criterion_count.shape[0]
                        * var_1_vs_var_2_criterion_count.shape[1]
                    )
                )
                .any()
                .any()
            ):
                criterion = False
        if validity_criterion == "koehler":
            # check if Koehler criterion is verified, paper: https://www.jstor.org/stable/2287455 (N**2/k >= 10 for symmetric null hypothesis, >= 100 for asymmetric ones)
            criterion = True
            if (var_1_vs_var_2_criterion.sum().sum()) ** 2 / (
                var_1_vs_var_2_criterion.shape[0] * var_1_vs_var_2_criterion.shape[1]
            ) < 10:
                criterion = False
        # perform the test or set p=0 by default
        if not criterion:
            # not possible to compute the test
            p = 0  # default to zero. As we are interested in causal discovery we prefer consider there exist a dependence instead of the opposite to not induce wrong knowledge
            stat = np.nan
            dof = np.nan
            crit = False
        else:
            crit = True
            stat, p, dof, _ = scipy.stats.chi2_contingency(var_1_vs_var_2)
        list_df_res_chi2 = [{"stat": stat, "p": p, "dof": dof, "crit": crit}]
        # print the result
        if to_print:
            if p <= prob_threshold:
                print(
                    "Dependent (reject H0 with alpha "
                    + str(prob_threshold * 100)
                    + "%): "
                    + str(var_1)
                    + " depends on "
                    + str(var_2)
                )
            else:
                print(
                    "Independent (fail to reject H0 with alpha "
                    + str(prob_threshold * 100)
                    + "%): "
                    + str(var_1)
                    + " indep of "
                    + str(var_2)
                )
    # conditional independence test
    else:
        list_df_res_chi2 = []
        dict_res = {}
        unique_values_set_cond = dataset[cond_set].copy()
        unique_values_set_cond["count"] = 0
        unique_values_set_cond = (
            unique_values_set_cond.groupby(cond_set).agg("count").reset_index()
        )
        unique_values_set_cond = unique_values_set_cond[cond_set]
        # Note: we are ignoring cases where the conditioned variable doesn't show up in the hidden variables
        # for each set of discrete values taken by the cond_set
        for i in range(unique_values_set_cond.shape[0]):
            set_cond_values = list(unique_values_set_cond.iloc[i])
            sub_dataset = dataset.copy()
            for ind_cond_var, cond_var in enumerate(
                cond_set
            ):  # filter on set_cond_values
                sub_dataset = sub_dataset[
                    sub_dataset[cond_var] == set_cond_values[ind_cond_var]
                ]
                dict_res[cond_var] = set_cond_values[ind_cond_var]
            var_1_vs_var_2 = pd.crosstab(sub_dataset[var_1], sub_dataset[var_2])
            # assess if the result of the test can be trusted
            criterion = True
            var_1_vs_var_2_criterion = var_1_vs_var_2.copy()
            var_1_vs_var_2_criterion_count = var_1_vs_var_2_criterion.copy()
            var_1_vs_var_2_criterion_count[var_1_vs_var_2_criterion_count < 5] = 0
            var_1_vs_var_2_criterion_count[var_1_vs_var_2_criterion_count >= 5] = 1
            if validity_criterion == "cochran":
                # check if Cochran criterion is verified
                if (
                    (var_1_vs_var_2_criterion == 0).any().any()
                ):  # there exist a cathegory without sample
                    # print("missing categ")
                    criterion = False
                if (
                    var_1_vs_var_2_criterion_count.sum().sum()
                    / (
                        var_1_vs_var_2_criterion_count.shape[0]
                        * var_1_vs_var_2_criterion_count.shape[1]
                    )
                    <= 0.8
                ):  # not 80% of the cathegories have at least 5 realizations
                    # print("missing 80%")
                    criterion = False
            if validity_criterion == "yarnold":
                # check if Yarnold criterion is verified
                criterion = True
                if (
                    (
                        var_1_vs_var_2_criterion
                        < 5
                        * var_1_vs_var_2_criterion_count.sum().sum()
                        / (
                            var_1_vs_var_2_criterion_count.shape[0]
                            * var_1_vs_var_2_criterion_count.shape[1]
                        )
                    )
                    .any()
                    .any()
                ):
                    criterion = False
            if validity_criterion == "koehler":
                # check if Koehler criterion is verified
                criterion = True
                if (var_1_vs_var_2_criterion.sum().sum()) ** 2 / (
                    var_1_vs_var_2_criterion.shape[0]
                    * var_1_vs_var_2_criterion.shape[1]
                ) < 10:
                    criterion = False
            # perform the test or set p=0 by default
            if not criterion:
                # not possible to compute the test
                p = 0  # default to zero. As we are interested in causal discovery we prefer consider there exist a dependence instead of the opposite to not induce wrong knowledge
                dict_res["stat"] = np.nan
                dict_res["p"] = 0
                dict_res["dof"] = np.nan
                dict_res["crit"] = False
            else:
                # test if var_1 and var_2 are independent
                stat, p, dof, _ = scipy.stats.chi2_contingency(var_1_vs_var_2)
                dict_res["stat"] = stat
                dict_res["p"] = p
                dict_res["dof"] = dof
                dict_res["crit"] = True
            list_df_res_chi2.append(dict_res.copy())
            if p <= prob_threshold:
                vars_indep = False
        # print the result
        if to_print:
            # if var_1 and var_2 are independent for all sets of values taken by cond_set, then, they are conditionally independent given cond_set
            if vars_indep:
                print(
                    "Independent (fail to reject H0 with alpha "
                    + str(prob_threshold * 100)
                    + "%): "
                    + str(var_1)
                    + " indep of "
                    + str(var_2)
                    + " given "
                    + str(cond_set)
                )
            else:
                print(
                    "Dependent (reject H0 with alpha "
                    + str(prob_threshold * 100)
                    + "%): "
                    + str(var_1)
                    + " depends on "
                    + str(var_2)
                    + " given "
                    + str(cond_set)
                )
    return pd.DataFrame.from_records(list_df_res_chi2)


def p_val_indep_cond_chi2(
    dataset: pd.DataFrame,
    var_1: str,
    var_2: str,
    cond_set: list,
    prob_threshold=0.05,
    validity_criterion="koehler",
):
    """Test wether two variables are independent conditionally to a set of other variables by testing,
    using the pearson's chi2 squared test. If these two variables are independent for each values taken by the conditionning set,
    they are considered conditionally independent to the set cond_set.
    Can only be applied to discrete variables.

    Args:
        dataset (pd.DataFrame): the dataset containing the samples
        var_1 (str): the first variable
        var_2 (str): the second varaible
        cond_set (list): the set of variables to condition on
        prob_threshold (float, optional): the value of alpha to reject the null hypothesis H0. Defaults to 0.05.
        validity_criterion (str, optional): the chosen criterion to assess wether the pearson's chi2 squared test result is reliable. Defaults to 'koehler'.
            If the criterion is not satisfied, the variables are considered dependent by default.
            This attribute can take the following values {'cochran', 'yarnold', 'koehler'}.

    Returns:
        float: the smallest p_value of all the tests
        boolean: True if the validity_criterion has been verified, otherwise False
    """
    df_res = test_indep_cond_chi2(
        dataset,
        var_1,
        var_2,
        cond_set,
        prob_threshold=prob_threshold,
        to_print=False,
        validity_criterion=validity_criterion,
    )
    p_val = df_res["p"].min()
    crit = df_res["crit"].min()
    p_vals = df_res["p"].tolist()
    crits = df_res["crit"].tolist()
    return p_val, crit, p_vals, crits
