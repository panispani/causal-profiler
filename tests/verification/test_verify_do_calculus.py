import os
import sys
import random
import numpy as np
import pytest
import torch

# Add the src directory to the path
current_dir = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, os.pardir))
src_dir = os.path.join(project_root, "src")
sys.path.insert(0, src_dir)

from verification.verify_do_calculus import (
    verify_rule1_insertion_deletion_observation,
    verify_rule2_action_observation_exchange,
    verify_rule3_insertion_deletion_action,
    verify_do_calculus,
)

from space_of_interest import (
    SpaceOfInterest,
    MechanismFamily,
    NoiseDistribution,
    VariableDataType,
    QueryType,
)
from causal_profiler import CausalProfiler, ErrorMetric


def create_test_scm_and_estimator(expected_edges):
    """
    Creates a random SCM, data_dict, and query_estimator using the given SpaceOfInterest config.

    Parameters
    ----------
    expected_edges : int
        Expected number of edges in SCM

    Returns
    -------
    data_dict, index_to_var, scm, query_estimator
    """
    # Configure SpaceOfInterest
    space = SpaceOfInterest(
        number_of_nodes=(4, 4),
        expected_edges=expected_edges,
        variable_dimensionality=(1, 1),
        mechanism_family=MechanismFamily.TABULAR,
        noise_distribution=NoiseDistribution.UNIFORM,
        noise_args=[-1, 1],
        number_of_noise_regions="N",
        number_of_categories=2,  # Binary variables for simplicity
        variable_type=VariableDataType.DISCRETE,
        markovian=True,
        semi_markovian=False,
        causal_graph=None,
        control_positivity=False,
        number_of_queries=1,
        query_type=QueryType.CONDITIONAL,
        number_of_data_points=50,  # Just need a small dataset
    )

    # Create CausalProfiler and generate samples
    profiler = CausalProfiler(
        space_of_interest=space,
        metric=ErrorMetric.L2,
        return_adjacency_matrix=False,
    )

    # Generate samples and queries
    (data_dict, (_, _), (_, index_to_var)) = profiler.generate_samples_and_queries()
    scm = profiler.sampler._scm
    query_estimator = profiler.sampler.query_estimator

    return data_dict, index_to_var, scm, query_estimator


def test_rule1_empty_graph():
    """Test rule 1 with an empty graph (no edges)."""
    # Set seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # Create SCM with no edges
    data_dict, index_to_var, scm, query_estimator = create_test_scm_and_estimator(
        expected_edges=0
    )

    # Choose variables for testing
    Y = index_to_var[0]  # Target variable
    Z = [index_to_var[1]]  # Observation to insert/delete
    X = [index_to_var[2]]  # Intervention
    W = []  # No extra conditioning

    # Test rule 1
    result = verify_rule1_insertion_deletion_observation(
        query_estimator=query_estimator,
        scm=scm,
        Y=Y,
        Z=Z,
        X=X,
        W=W,
        data_dict=data_dict,
        js_threshold=0.05,
        aggregation_method="mean",
        n_samples=5000,
    )

    # In an empty graph, all nodes should be d-separated
    assert result[
        "d_separation_holds"
    ], "Variables should be d-separated in empty graph"

    # Rule should be verified (if d-separation holds and we have results)
    if result["rule_verified"] is not None:
        assert result["rule_verified"], "Rule 1 should be verified in empty graph"


def test_rule2_chain_graph():
    """Test rule 2 with a chain graph (X → Z → Y)."""
    # Set seed for reproducibility
    random.seed(43)
    np.random.seed(43)
    torch.manual_seed(43)

    # Create SCM with a few edges (aiming for chain-like)
    data_dict, index_to_var, scm, query_estimator = create_test_scm_and_estimator(
        expected_edges=2
    )

    # Choose variables for testing - we'll try multiple combinations
    # since we don't control the graph structure precisely
    for i in range(3):  # Try a few times
        Y = index_to_var[i]  # Target variable
        Z = [index_to_var[(i + 1) % 4]]  # Observation/action variable
        X = [index_to_var[(i + 2) % 4]]  # Intervention
        W = []  # No extra conditioning

        # Test rule 2
        result = verify_rule2_action_observation_exchange(
            query_estimator=query_estimator,
            scm=scm,
            Y=Y,
            Z=Z,
            X=X,
            W=W,
            data_dict=data_dict,
            js_threshold=0.05,
            aggregation_method="mean",
            n_samples=5000,
        )

        # Output the result for debugging
        print(
            f"Rule 2 test {i}: d-separation: {result['d_separation_holds']}, verified: {result['rule_verified']}"
        )

        # Some combinations should lead to d-separation in reasonable graphs
        if result["d_separation_holds"]:
            # If d-separation holds, rule should be verified
            if result["rule_verified"] is not None:
                assert result[
                    "rule_verified"
                ], "Rule 2 should be verified when d-separation holds"
                break


def test_rule3_fork_graph():
    """Test rule 3 with a fork-like graph."""
    # Set seed for reproducibility
    random.seed(44)
    np.random.seed(44)
    torch.manual_seed(44)

    # Create SCM with a few edges (aiming for fork-like)
    data_dict, index_to_var, scm, query_estimator = create_test_scm_and_estimator(
        expected_edges=3
    )

    # Choose variables for testing - we'll try multiple combinations
    for i in range(3):  # Try a few combinations
        Y = index_to_var[i]  # Target variable
        Z = [index_to_var[(i + 1) % 4]]  # Action variable
        X = [index_to_var[(i + 2) % 4]]  # Intervention
        W = [index_to_var[(i + 3) % 4]]  # Conditioning

        # Test rule 3
        result = verify_rule3_insertion_deletion_action(
            query_estimator=query_estimator,
            scm=scm,
            Y=Y,
            Z=Z,
            X=X,
            W=W,
            data_dict=data_dict,
            js_threshold=0.05,
            aggregation_method="mean",
            n_samples=5000,
        )

        # Output the result for debugging
        print(
            f"Rule 3 test {i}: d-separation: {result['d_separation_holds']}, verified: {result['rule_verified']}"
        )
        print(f"Z(W): {result.get('z_w', [])}")

        if result["d_separation_holds"]:
            # If d-separation holds, rule should be verified
            if result["rule_verified"] is not None:
                assert result[
                    "rule_verified"
                ], "Rule 3 should be verified when d-separation holds"
                break


def test_full_do_calculus_verification():
    """Test the combined do-calculus verification function."""
    # Set seed for reproducibility
    random.seed(45)
    np.random.seed(45)
    torch.manual_seed(45)

    # Create SCM
    data_dict, index_to_var, scm, query_estimator = create_test_scm_and_estimator(
        expected_edges=1  # Simple graph for faster testing
    )

    # Choose variables for testing
    Y = index_to_var[0]  # Target variable
    Z = [index_to_var[1]]  # Variables to test in rules
    X = [index_to_var[2]]  # Intervention
    W = []  # No extra conditioning

    # Test do-calculus verification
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
        n_samples=5000,
    )

    # Verify that we get results for each rule
    assert "rule1_results" in results
    assert "rule2_results" in results
    assert "rule3_results" in results

    print("Do-calculus verification results:")
    print(f"Rule 1 d-separation: {results['rule1_results']['d_separation_holds']}")
    print(f"Rule 2 d-separation: {results['rule2_results']['d_separation_holds']}")
    print(f"Rule 3 d-separation: {results['rule3_results']['d_separation_holds']}")

    # For any rule where d-separation holds, verify the rule is checked
    if results["rule1_results"]["d_separation_holds"]:
        assert (
            results["rule1_results"]["rule_verified"] is not None
            or not results["rule1_results"]["js_divergences"]
        ), "Rule 1 should be verified or have no valid tests when d-separation holds"

    if results["rule2_results"]["d_separation_holds"]:
        assert (
            results["rule2_results"]["rule_verified"] is not None
            or not results["rule2_results"]["js_divergences"]
        ), "Rule 2 should be verified or have no valid tests when d-separation holds"

    if results["rule3_results"]["d_separation_holds"]:
        assert (
            results["rule3_results"]["rule_verified"] is not None
            or not results["rule3_results"]["js_divergences"]
        ), "Rule 3 should be verified or have no valid tests when d-separation holds"
