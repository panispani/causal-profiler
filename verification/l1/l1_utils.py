"""
Common utility functions: enumerating condition sets, listing all pairwise tests, etc.
"""

import pandas as pd
import numpy as np
from itertools import combinations


def list_condition_vars(
    variable_1: str, variable_2: str, variable_list: list, max_nb_conditional_vars=2
):
    """Compute all the possible sets of conditioned variables given a pair of variables

    Parameters
    ----------
    variable_1 : str
        name of the first variable
    variable_2 : _str
        name of the second variable
    variable_list : list of str
        list of variables that can be conditioned on
    max_nb_conditional_vars : int
        maximum number of variables to condition on for the independence test. Defaults to 2.

    Returns
    -------
    pandas.DataFrame
        dataframe with the possible conditioned test given the independence test variable
        variable_1, variable_2 : name of the independence test variables
        cond_var_1, ..., cond_var_n : name of the variables on which we are conditionning, can be None
    """
    conditional_vars_df = pd.DataFrame()
    for nb_conditional_vars in range(1, max_nb_conditional_vars + 1):
        if nb_conditional_vars > len(variable_list):
            break
        data_combinations = list(combinations(variable_list, nb_conditional_vars))
        data_combinations = list(zip(*data_combinations))
        temp_df = pd.DataFrame()
        temp_df["cond_var_1"] = data_combinations[0]
        for nb_conditional_vars_index in range(1, max_nb_conditional_vars):
            temp_df["cond_var_" + str(nb_conditional_vars_index + 1)] = (
                data_combinations[nb_conditional_vars_index]
                if nb_conditional_vars >= nb_conditional_vars_index + 1
                else None
            )
        conditional_vars_df = pd.concat([conditional_vars_df, temp_df])
    # add `variable_*` columns
    conditional_vars_df["variable_1"] = variable_1
    conditional_vars_df["variable_2"] = variable_2

    # reorder columns
    # conditional_vars_df = conditional_vars_df[["variable_1", "variable_2", "cond_var_1", "cond_var_2", "cond_var_3"]]

    return conditional_vars_df


def list_all_cond_indep_tests(df_data: pd.DataFrame, max_nb_conditional_vars=2):
    """List all the possible conditional independence test combinations

    Parameters
    ----------
    df_data : pandas.DataFrame
        dataframe with one row per observation and variable names as columns
    max_nb_conditional_vars : int
        maximum number of of variables to condition on for the independence test. Defaults to 2.

    Returns
    -------
    pandas.DataFrame
        dataframe with all the possible conditionnal independence tests with at most max_nb_conditional_vars conditioned variables. One row is one test.
        variable_1, variable_2 : name of the independence test variables
        cond_var_1, ..., cond_var_n : name of the variables on which we are conditionning, can be None
    """
    res = pd.DataFrame()

    # enumerate all the indep. tests
    data_combinations = list(
        combinations(df_data.columns, 2)
    )  # store all possible combination of 2 variables
    data_combinations_zip = list(zip(*data_combinations))
    res["variable_1"] = data_combinations_zip[0]
    res["variable_2"] = data_combinations_zip[1]

    # enumerate all the cond. indep. tests
    conditioned_test = pd.DataFrame()
    for variable_1, variable_2 in data_combinations:
        # for each pair of variables, retrieve all the other possible variables to condition on
        other_vars = df_data.drop([variable_1, variable_2], axis=1).columns.to_list()
        # compute all possible triplets of conditioned variables
        if len(other_vars) != 0:
            temp_df = list_condition_vars(
                variable_1,
                variable_2,
                other_vars,
                max_nb_conditional_vars=max_nb_conditional_vars,
            )
        # concat the combination of each independence test
        conditioned_test = pd.concat([conditioned_test, temp_df], ignore_index=True)

    # concat the tow dataframes
    res = (
        pd.concat([res, conditioned_test]).reset_index(drop=True).replace(np.nan, None)
    )

    # Convert all columns that should be integers back to pandas' nullable integer type
    for col in conditioned_test.columns:
        if conditioned_test[col].dtype == int:  # Check original dtype
            res[col] = res[col].astype("Int64")  # Convert back to nullable integer
            res[col] = (
                res[col].astype(object).where(pd.notna(res[col]), None)
            )  # Ensure None instead of <NA>
    return res
