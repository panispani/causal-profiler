"""
Utility for checking d-separation in a DAG, using networkx's `nx.d_separated`.
"""

import networkx as nx
import pandas as pd


def test_d_separations(
    df_tests: pd.DataFrame, causal_graph: nx.DiGraph, max_nb_conditional_vars=2
):
    """Test whether several sets of varaibles are d-separated in a given causal graph.

    Parameters
    ----------
    df_tests : pandas.DataFrame
        dataframe with one row per set of varaibles to test for d-separation and variable names as columns
            variable_1, variable_2 : name of the independence test variables
            cond_var_1, ..., cond_var_n : name of the variables on which to condition, can be None
    causal_graph : networkx.DiGraph
        a networkx DAG corresponding to the causal graph specification
    max_nb_conditional_vars : int
        maximum number of of variables to condition on for the independence test. Defaults to 2.

    Returns
    -------
    pandas.DataFrame
        dataframe with the d-separation results
        variable_1, variable_2 : name of the independence test variables
        cond_var_1, cond_var_2, cond_var_3, ... : name of the variables on which to condition, can be None
        d_separated : True if `variable_1` and `variable_2` are d-separated by cond_var_1, cond_var_2, cond_var_3, ... in the graph causal_graph
    """
    cond_vars_columns_list = [
        "cond_var_" + str(i) for i in range(1, max_nb_conditional_vars + 1)
    ]
    df_tests["d_separated"] = df_tests.apply(
        lambda row: nx.d_separated(
            causal_graph,
            {
                row["variable_1"],
            },
            {
                row["variable_2"],
            },
            row[cond_vars_columns_list].dropna().values,
        ),
        axis=1,
    )
    return df_tests
