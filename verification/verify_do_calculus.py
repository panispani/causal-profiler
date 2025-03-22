import numpy as np
import networkx as nx
from typing import List, Dict, Optional, Tuple, Any, Set
from itertools import product

if __name__ != "__main__":
    from query import Query


def build_modified_graph(
    scm,
    intervention_variables: List[str] = None,
    observation_variables: List[str] = None,
) -> nx.DiGraph:
    """
    Build the modified graph G_bar_X,underline_Z needed for do-calculus rules.

    Parameters
    ----------
    scm : SCM
        The structural causal model
    intervention_variables : List[str]
        Variables that have been intervened on (X in the notation)
    observation_variables : List[str]
        Variables whose outgoing edges should be removed (Z in the notation)

    Returns
    -------
    nx.DiGraph
        The modified DAG with appropriate edges removed
    """
    # Start with a clean DAG
    G = nx.DiGraph()

    # Add all variables as nodes
    for var_id in scm.variables.keys():
        G.add_node(var_id)

    # Add all edges
    for from_var, to_vars in scm.children.items():
        for to_var in to_vars:
            G.add_edge(from_var, to_var)

    # Remove incoming edges to intervention variables (G_bar_X)
    if intervention_variables:
        edges_to_remove = []
        for intervention_var in intervention_variables:
            for parent in scm.parents.get(intervention_var, []):
                edges_to_remove.append((parent, intervention_var))
        G.remove_edges_from(edges_to_remove)

    # Remove outgoing edges from observation variables (G_underline_Z)
    if observation_variables:
        edges_to_remove = []
        for obs_var in observation_variables:
            for child in scm.children.get(obs_var, []):
                edges_to_remove.append((obs_var, child))
        G.remove_edges_from(edges_to_remove)

    return G


def js_divergence(p, q):
    """
    Computes JS divergence between two probability distributions.

    Parameters
    ----------
    p, q : np.ndarray
        The two probability distributions to compare

    Returns
    -------
    float
        The Jensen-Shannon divergence between p and q
    """
    eps = 1e-12
    p = np.maximum(p, eps)
    q = np.maximum(q, eps)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)

    def kl_div(x, y):
        return np.sum(x * np.log(x / y))

    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def extract_domain(
    scm, var_name: str, data_dict: Optional[Dict[str, np.ndarray]] = None
):
    """
    Extract the domain (possible values) for a variable.

    Parameters
    ----------
    scm : SCM
        The structural causal model
    var_name : str
        The variable name
    data_dict : Dict[str, np.ndarray], optional
        If provided, extract unique values from this dataset

    Returns
    -------
    List
        The domain of possible values for the variable
    """
    if data_dict is not None:
        # Use unique values from data_dict
        return sorted(np.unique(data_dict[var_name].flatten()))
    else:
        # Use SCM info, domain = [0, 1, ..., num_vals-1]
        num_vals = scm.variables[var_name].num_discrete_values
        return list(range(num_vals))


def verify_rule1_insertion_deletion_observation(
    query_estimator,
    scm,
    Y: str,
    Z: List[str],
    X: List[str],
    W: List[str],
    data_dict: Optional[Dict[str, np.ndarray]] = None,
    js_threshold: float = 0.05,
    aggregation_method: str = "mean",
    n_samples: int = 10000,
):
    """
    Verify Rule 1 of do-calculus: Insertion/deletion of observation.

    If Y and Z are d-separated by X ∪ W in G_bar_X, then:
    P(Y | do(X), W, Z) = P(Y | do(X), W)

    Parameters
    ----------
    query_estimator : object
        An estimator with methods:
            - evaluate_query(scm, query) -> float
    scm : SCM
        The structural causal model
    Y : str
        Target variable name
    Z : List[str]
        Observation variables to insert/delete
    X : List[str]
        Intervention variables
    W : List[str]
        Additional conditioning variables
    data_dict : Dict[str, np.ndarray], optional
        If provided, extract unique values from this dataset
    js_threshold : float, default 0.05
        Threshold for JS divergence to accept equivalence
    aggregation_method : str, default "mean"
        Method to aggregate JS divergences across all value combinations
    n_samples : int, default 10000
        Number of samples for the query_estimator

    Returns
    -------
    Dict
        Dictionary with test results including:
        - d_separation_holds: whether Y and Z are d-separated by X ∪ W in G_bar_X
        - js_divergences: list of JS divergences for each value combination
        - aggregated_js: aggregated JS divergence
        - rule_verified: whether the rule holds (test passed)
        - skipped_values: combinations that were skipped due to NaN
    """
    query_estimator.n_samples = n_samples

    # Check d-separation in G_bar_X
    G_bar_X = build_modified_graph(scm, intervention_variables=X)
    d_separated = nx.d_separated(G_bar_X, {Y}, set(Z), set(X + W))

    if not d_separated:
        # If d-separation doesn't hold, rule doesn't apply
        return {
            "d_separation_holds": False,
            "js_divergences": [],
            "aggregated_js": None,
            "rule_verified": None,
            "skipped_values": [],
            "js_threshold": js_threshold,
            "aggregation_method": aggregation_method,
        }

    # Extract domains
    Y_domain = extract_domain(scm, Y, data_dict)
    X_domains = [extract_domain(scm, x_var, data_dict) for x_var in X]
    W_domains = [extract_domain(scm, w_var, data_dict) for w_var in W]
    Z_domains = [extract_domain(scm, z_var, data_dict) for z_var in Z]

    # Get all value combinations
    X_combinations = list(product(*X_domains))
    W_combinations = list(product(*W_domains)) if W else [()]
    Z_combinations = list(product(*Z_domains)) if Z else [()]

    # For each combination of X, W, Z values, compare the distributions
    js_values = []
    skipped_values = []

    for x_vals in X_combinations:
        for w_vals in W_combinations:
            for z_vals in Z_combinations:
                # Build and evaluate P(Y | do(X=x), W=w, Z=z)
                left_dists = []
                for y_val in Y_domain:
                    # Create query for P(Y=y | do(X=x), W=w, Z=z)
                    left_query = Query.createInterventionalProb(
                        Y=[scm.variables[Y]],
                        T=[scm.variables[x] for x in X],
                        X=[scm.variables[w] for w in W] + [scm.variables[z] for z in Z],
                        Y_value=y_val,
                        T_value=list(x_vals),
                        X_value=list(w_vals) + list(z_vals),
                    )
                    left_prob = query_estimator.evaluate_query(scm, left_query)
                    left_dists.append(left_prob)

                # Build and evaluate P(Y | do(X=x), W=w)
                right_dists = []
                for y_val in Y_domain:
                    # Create query for P(Y=y | do(X=x), W=w)
                    right_query = Query.createInterventionalProb(
                        Y=[scm.variables[Y]],
                        T=[scm.variables[x] for x in X],
                        X=[scm.variables[w] for w in W],
                        Y_value=y_val,
                        T_value=list(x_vals),
                        X_value=list(w_vals),
                    )
                    right_prob = query_estimator.evaluate_query(scm, right_query)
                    right_dists.append(right_prob)

                # Skip if any value is NaN
                if any(np.isnan(p) for p in left_dists) or any(
                    np.isnan(p) for p in right_dists
                ):
                    skipped_values.append((x_vals, w_vals, z_vals))
                    continue

                # Compute JS divergence
                js_val = js_divergence(np.array(left_dists), np.array(right_dists))
                js_values.append(js_val)

    # Aggregate results
    aggregation_func = {"max": max, "mean": np.mean, "median": np.median}
    if len(js_values) > 0:
        aggregated_js = aggregation_func[aggregation_method](js_values)
        rule_verified = aggregated_js <= js_threshold
    else:
        aggregated_js = np.nan
        rule_verified = None

    return {
        "d_separation_holds": True,
        "js_divergences": js_values,
        "aggregated_js": aggregated_js,
        "rule_verified": rule_verified,
        "skipped_values": skipped_values,
        "js_threshold": js_threshold,
        "aggregation_method": aggregation_method,
    }


def verify_rule2_action_observation_exchange(
    query_estimator,
    scm,
    Y: str,
    Z: List[str],
    X: List[str],
    W: List[str],
    data_dict: Optional[Dict[str, np.ndarray]] = None,
    js_threshold: float = 0.05,
    aggregation_method: str = "mean",
    n_samples: int = 10000,
):
    """
    Verify Rule 2 of do-calculus: Action/observation exchange.

    If Y and Z are d-separated by X ∪ W in G_bar_X,underline_Z, then:
    P(Y | do(X), do(Z), W) = P(Y | do(X), Z, W)

    Parameters
    ----------
    query_estimator : object
        An estimator with methods:
            - evaluate_query(scm, query) -> float
    scm : SCM
        The structural causal model
    Y : str
        Target variable name
    Z : List[str]
        Variables to be changed between intervention and observation
    X : List[str]
        Intervention variables
    W : List[str]
        Additional conditioning variables
    data_dict : Dict[str, np.ndarray], optional
        If provided, extract unique values from this dataset
    js_threshold : float, default 0.05
        Threshold for JS divergence to accept equivalence
    aggregation_method : str, default "mean"
        Method to aggregate JS divergences across all value combinations
    n_samples : int, default 10000
        Number of samples for the query_estimator

    Returns
    -------
    Dict
        Dictionary with test results including:
        - d_separation_holds: whether Y and Z are d-separated by X ∪ W in G_bar_X,underline_Z
        - js_divergences: list of JS divergences for each value combination
        - aggregated_js: aggregated JS divergence
        - rule_verified: whether the rule holds (test passed)
        - skipped_values: combinations that were skipped due to NaN
    """
    query_estimator.n_samples = n_samples

    # Check d-separation in G_bar_X,underline_Z
    G_bar_X_underline_Z = build_modified_graph(
        scm, intervention_variables=X, observation_variables=Z
    )
    d_separated = nx.d_separated(G_bar_X_underline_Z, {Y}, set(Z), set(X + W))

    if not d_separated:
        # If d-separation doesn't hold, rule doesn't apply
        return {
            "d_separation_holds": False,
            "js_divergences": [],
            "aggregated_js": None,
            "rule_verified": None,
            "skipped_values": [],
            "js_threshold": js_threshold,
            "aggregation_method": aggregation_method,
        }

    # Extract domains
    Y_domain = extract_domain(scm, Y, data_dict)
    X_domains = [extract_domain(scm, x_var, data_dict) for x_var in X]
    W_domains = [extract_domain(scm, w_var, data_dict) for w_var in W]
    Z_domains = [extract_domain(scm, z_var, data_dict) for z_var in Z]

    # Get all value combinations
    X_combinations = list(product(*X_domains))
    W_combinations = list(product(*W_domains)) if W else [()]
    Z_combinations = list(product(*Z_domains))

    # For each combination of X, W, Z values, compare the distributions
    js_values = []
    skipped_values = []

    for x_vals in X_combinations:
        for w_vals in W_combinations:
            for z_vals in Z_combinations:
                # Build and evaluate P(Y | do(X=x), do(Z=z), W=w)
                left_dists = []
                for y_val in Y_domain:
                    # Combine X and Z into a single intervention set
                    combined_intervention_vars = [scm.variables[x] for x in X] + [
                        scm.variables[z] for z in Z
                    ]
                    combined_intervention_vals = list(x_vals) + list(z_vals)

                    # Create query for P(Y=y | do(X=x), do(Z=z), W=w)
                    left_query = Query.createInterventionalProb(
                        Y=[scm.variables[Y]],
                        T=combined_intervention_vars,
                        X=[scm.variables[w] for w in W],
                        Y_value=y_val,
                        T_value=combined_intervention_vals,
                        X_value=list(w_vals),
                    )
                    left_prob = query_estimator.evaluate_query(scm, left_query)
                    left_dists.append(left_prob)

                # Build and evaluate P(Y | do(X=x), Z=z, W=w)
                right_dists = []
                for y_val in Y_domain:
                    # Create query for P(Y=y | do(X=x), Z=z, W=w)
                    right_query = Query.createInterventionalProb(
                        Y=[scm.variables[Y]],
                        T=[scm.variables[x] for x in X],
                        X=[scm.variables[z] for z in Z] + [scm.variables[w] for w in W],
                        Y_value=y_val,
                        T_value=list(x_vals),
                        X_value=list(z_vals) + list(w_vals),
                    )
                    right_prob = query_estimator.evaluate_query(scm, right_query)
                    right_dists.append(right_prob)

                # Skip if any value is NaN
                if any(np.isnan(p) for p in left_dists) or any(
                    np.isnan(p) for p in right_dists
                ):
                    skipped_values.append((x_vals, w_vals, z_vals))
                    continue

                # Compute JS divergence
                js_val = js_divergence(np.array(left_dists), np.array(right_dists))
                js_values.append(js_val)

    # Aggregate results
    aggregation_func = {"max": max, "mean": np.mean, "median": np.median}
    if len(js_values) > 0:
        aggregated_js = aggregation_func[aggregation_method](js_values)
        rule_verified = aggregated_js <= js_threshold
    else:
        aggregated_js = np.nan
        rule_verified = None

    return {
        "d_separation_holds": True,
        "js_divergences": js_values,
        "aggregated_js": aggregated_js,
        "rule_verified": rule_verified,
        "skipped_values": skipped_values,
        "js_threshold": js_threshold,
        "aggregation_method": aggregation_method,
    }


def verify_rule3_insertion_deletion_action(
    query_estimator,
    scm,
    Y: str,
    Z: List[str],
    X: List[str],
    W: List[str],
    data_dict: Optional[Dict[str, np.ndarray]] = None,
    js_threshold: float = 0.05,
    aggregation_method: str = "mean",
    n_samples: int = 10000,
):
    """
    Verify Rule 3 of do-calculus: Insertion/deletion of action.

    If Y and Z are d-separated by X ∪ W in G_bar_X,bar_Z(W), then:
    P(Y | do(X), do(Z), W) = P(Y | do(X), W)

    where Z(W) is the set of Z variables that are not ancestors of any W in G_bar_X.

    Parameters
    ----------
    query_estimator : object
        An estimator with methods:
            - evaluate_query(scm, query) -> float
    scm : SCM
        The structural causal model
    Y : str
        Target variable name
    Z : List[str]
        Variables to be inserted/deleted as interventions
    X : List[str]
        Intervention variables
    W : List[str]
        Additional conditioning variables
    data_dict : Dict[str, np.ndarray], optional
        If provided, extract unique values from this dataset
    js_threshold : float, default 0.05
        Threshold for JS divergence to accept equivalence
    aggregation_method : str, default "mean"
        Method to aggregate JS divergences across all value combinations
    n_samples : int, default 10000
        Number of samples for the query_estimator

    Returns
    -------
    Dict
        Dictionary with test results including:
        - d_separation_holds: whether Y and Z are d-separated by X ∪ W in G_bar_X,bar_Z(W)
        - js_divergences: list of JS divergences for each value combination
        - aggregated_js: aggregated JS divergence
        - rule_verified: whether the rule holds (test passed)
        - skipped_values: combinations that were skipped due to NaN
        - z_w: the subset of Z that are not ancestors of W in G_bar_X
    """
    query_estimator.n_samples = n_samples

    # First, build G_bar_X
    G_bar_X = build_modified_graph(scm, intervention_variables=X)

    # Find Z(W): subset of Z not ancestors of any W in G_bar_X
    Z_set = set(Z)

    # If W is empty, Z(W) = Z
    if not W:
        Z_W = Z.copy()
    else:
        # For each W, find ancestors in G_bar_X
        ancestors_of_W = set()
        for w in W:
            if w in G_bar_X.nodes():
                ancestors_of_W.update(nx.ancestors(G_bar_X, w))
                ancestors_of_W.add(w)  # Include W itself

        # Z(W) = Z - (Z ∩ ancestors_of_W)
        Z_W = list(Z_set - (Z_set & ancestors_of_W))

    # Now build G_bar_X,bar_Z(W)
    G_bar_X_bar_Z_W = build_modified_graph(scm, intervention_variables=X + Z_W)

    # Check d-separation
    d_separated = nx.d_separated(G_bar_X_bar_Z_W, {Y}, set(Z), set(X + W))

    if not d_separated:
        # If d-separation doesn't hold, rule doesn't apply
        return {
            "d_separation_holds": False,
            "js_divergences": [],
            "aggregated_js": None,
            "rule_verified": None,
            "skipped_values": [],
            "js_threshold": js_threshold,
            "aggregation_method": aggregation_method,
            "z_w": Z_W,
        }

    # Extract domains
    Y_domain = extract_domain(scm, Y, data_dict)
    X_domains = [extract_domain(scm, x_var, data_dict) for x_var in X]
    W_domains = [extract_domain(scm, w_var, data_dict) for w_var in W]
    Z_domains = [extract_domain(scm, z_var, data_dict) for z_var in Z]

    # Get all value combinations
    X_combinations = list(product(*X_domains))
    W_combinations = list(product(*W_domains)) if W else [()]
    Z_combinations = list(product(*Z_domains))

    # For each combination of X, W, Z values, compare the distributions
    js_values = []
    skipped_values = []

    for x_vals in X_combinations:
        for w_vals in W_combinations:
            for z_vals in Z_combinations:
                # Build and evaluate P(Y | do(X=x), do(Z=z), W=w)
                left_dists = []
                for y_val in Y_domain:
                    # Combine X and Z into a single intervention set
                    combined_intervention_vars = [scm.variables[x] for x in X] + [
                        scm.variables[z] for z in Z
                    ]
                    combined_intervention_vals = list(x_vals) + list(z_vals)

                    # Create query for P(Y=y | do(X=x), do(Z=z), W=w)
                    left_query = Query.createInterventionalProb(
                        Y=[scm.variables[Y]],
                        T=combined_intervention_vars,
                        X=[scm.variables[w] for w in W],
                        Y_value=y_val,
                        T_value=combined_intervention_vals,
                        X_value=list(w_vals),
                    )
                    left_prob = query_estimator.evaluate_query(scm, left_query)
                    left_dists.append(left_prob)

                # Build and evaluate P(Y | do(X=x), W=w)
                right_dists = []
                for y_val in Y_domain:
                    # Create query for P(Y=y | do(X=x), W=w)
                    right_query = Query.createInterventionalProb(
                        Y=[scm.variables[Y]],
                        T=[scm.variables[x] for x in X],
                        X=[scm.variables[w] for w in W],
                        Y_value=y_val,
                        T_value=list(x_vals),
                        X_value=list(w_vals),
                    )
                    right_prob = query_estimator.evaluate_query(scm, right_query)
                    right_dists.append(right_prob)

                # Skip if any value is NaN
                if any(np.isnan(p) for p in left_dists) or any(
                    np.isnan(p) for p in right_dists
                ):
                    skipped_values.append((x_vals, w_vals, z_vals))
                    continue

                # Compute JS divergence
                js_val = js_divergence(np.array(left_dists), np.array(right_dists))
                js_values.append(js_val)

    # Aggregate results
    aggregation_func = {"max": max, "mean": np.mean, "median": np.median}
    if len(js_values) > 0:
        aggregated_js = aggregation_func[aggregation_method](js_values)
        rule_verified = aggregated_js <= js_threshold
    else:
        aggregated_js = np.nan
        rule_verified = None

    return {
        "d_separation_holds": True,
        "js_divergences": js_values,
        "aggregated_js": aggregated_js,
        "rule_verified": rule_verified,
        "skipped_values": skipped_values,
        "js_threshold": js_threshold,
        "aggregation_method": aggregation_method,
        "z_w": Z_W,
    }


def verify_do_calculus(
    query_estimator,
    scm,
    Y: str,
    Z: List[str],
    X: List[str],
    W: List[str],
    data_dict: Optional[Dict[str, np.ndarray]] = None,
    js_threshold: float = 0.05,
    aggregation_method: str = "mean",
    n_samples: int = 10000,
):
    """
    Verify all three rules of the do-calculus for the given variables.

    Parameters
    ----------
    query_estimator : object
        An estimator with methods:
            - evaluate_query(scm, query) -> float
    scm : SCM
        The structural causal model
    Y : str
        Target variable name
    Z : List[str]
        Variables for Z in do-calculus rules
    X : List[str]
        Intervention variables
    W : List[str]
        Additional conditioning variables
    data_dict : Dict[str, np.ndarray], optional
        If provided, extract unique values from this dataset
    js_threshold : float, default 0.05
        Threshold for JS divergence to accept equivalence
    aggregation_method : str, default "mean"
        Method to aggregate JS divergences across all value combinations
    n_samples : int, default 10000
        Number of samples for the query_estimator

    Returns
    -------
    Dict
        Dictionary with test results for all three rules
    """
    rule1_results = verify_rule1_insertion_deletion_observation(
        query_estimator=query_estimator,
        scm=scm,
        Y=Y,
        Z=Z,
        X=X,
        W=W,
        data_dict=data_dict,
        js_threshold=js_threshold,
        aggregation_method=aggregation_method,
        n_samples=n_samples,
    )

    rule2_results = verify_rule2_action_observation_exchange(
        query_estimator=query_estimator,
        scm=scm,
        Y=Y,
        Z=Z,
        X=X,
        W=W,
        data_dict=data_dict,
        js_threshold=js_threshold,
        aggregation_method=aggregation_method,
        n_samples=n_samples,
    )

    rule3_results = verify_rule3_insertion_deletion_action(
        query_estimator=query_estimator,
        scm=scm,
        Y=Y,
        Z=Z,
        X=X,
        W=W,
        data_dict=data_dict,
        js_threshold=js_threshold,
        aggregation_method=aggregation_method,
        n_samples=n_samples,
    )

    return {
        "rule1_results": rule1_results,
        "rule2_results": rule2_results,
        "rule3_results": rule3_results,
        "variables": {
            "Y": Y,
            "Z": Z,
            "X": X,
            "W": W,
        },
    }


if __name__ == "__main__":
    import os
    import sys
    import random
    import torch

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
    from query import Query

    # Set seed for reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Generate an SCM, data, and a query estimator
    space = SpaceOfInterest(
        number_of_nodes=(4, 4),
        expected_edges=2,
        variable_dimensionality=(1, 1),
        mechanism_family=MechanismFamily.TABULAR,
        noise_distribution=NoiseDistribution.UNIFORM,
        noise_args=[-1, 1],
        number_of_noise_regions="N",
        number_of_categories=2,
        variable_type=VariableDataType.DISCRETE,
        markovian=True,
        semi_markovian=False,
        causal_graph=None,
        control_positivity=False,
        number_of_queries=1,
        query_type=QueryType.CONDITIONAL,
        number_of_data_points=50,
    )
    profiler = CausalProfiler(
        space_of_interest=space,
        metric=ErrorMetric.L2,
        return_adjacency_matrix=False,
    )

    (data_dict, (_, _), (_, index_to_var)) = profiler.generate_samples_and_queries()
    scm = profiler.sampler._scm
    query_estimator = profiler.sampler.query_estimator

    # Set up variables for testing
    if len(index_to_var) >= 4:
        Y, Z, X, W = (
            index_to_var[0],
            [index_to_var[1]],
            [index_to_var[2]],
            [index_to_var[3]],
        )
    else:
        # If not enough variables, adjust accordingly
        Y = index_to_var[0]
        Z = [index_to_var[1]] if len(index_to_var) > 1 else []
        X = [index_to_var[2]] if len(index_to_var) > 2 else []
        W = []

    # Test the do-calculus verification
    results = verify_do_calculus(
        query_estimator=query_estimator,
        scm=scm,
        Y=Y,
        Z=Z,
        X=X,
        W=W,
        data_dict=data_dict,
        js_threshold=0.05,
        aggregation_method="mean",
    )

    print("DO-CALCULUS VERIFICATION RESULTS:")
    print(f"Variables: Y={Y}, Z={Z}, X={X}, W={W}")

    print("\nRule 1 (Insertion/deletion of observation):")
    print(f"D-separation holds: {results['rule1_results']['d_separation_holds']}")
    if results["rule1_results"]["d_separation_holds"]:
        print(f"Rule verified: {results['rule1_results']['rule_verified']}")
        print(f"Aggregated JS: {results['rule1_results']['aggregated_js']}")

    print("\nRule 2 (Action/observation exchange):")
    print(f"D-separation holds: {results['rule2_results']['d_separation_holds']}")
    if results["rule2_results"]["d_separation_holds"]:
        print(f"Rule verified: {results['rule2_results']['rule_verified']}")
        print(f"Aggregated JS: {results['rule2_results']['aggregated_js']}")

    print("\nRule 3 (Insertion/deletion of action):")
    print(f"D-separation holds: {results['rule3_results']['d_separation_holds']}")
    if results["rule3_results"]["d_separation_holds"]:
        print(f"Z(W): {results['rule3_results'].get('z_w', [])}")
        print(f"Rule verified: {results['rule3_results']['rule_verified']}")
        print(f"Aggregated JS: {results['rule3_results']['aggregated_js']}")
