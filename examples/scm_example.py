import os
import sys

current_dir = os.path.dirname(os.path.realpath(__file__))
# Get the root directory of the project
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, "src"))
# Add the project root directory to the Python path
sys.path.insert(0, project_root)

from scm import SCM
from variable import Variable


def example_linear_scm():
    """Linear SCM with Additive Noise"""
    # Define variables
    X = Variable(name="X", variable_type="continuous")
    Y = Variable(name="Y", variable_type="continuous")
    Z = Variable(name="Z", variable_type="continuous")

    # Initialize SCM
    scm = SCM(
        variables=[X, Y, Z],
        noise_distribution="gaussian",
        noise_mode="additive",
        noise_args=[0, 1],
    )

    # Add edges
    scm.add_edge(X, Y)
    scm.add_edge(Y, Z)

    # Set mechanisms
    scm.set_function(X, "linear")
    scm.set_function(Y, "linear")
    scm.set_function(Z, "linear")

    # Sample noise variables
    scm.sample_noise_variables()

    # Compute variables
    scm.compute_variable(Z)

    # Print values
    print(f"X: {X.value}")
    print(f"Y: {Y.value}")
    print(f"Z: {Z.value}")


def example_nn_scm():
    """SCM with Neural Network Mechanism and Multiplicative Noise"""
    # Define variables
    A = Variable(name="A", variable_type="continuous")
    B = Variable(name="B", variable_type="continuous")
    C = Variable(name="C", variable_type="continuous")

    # Initialize SCM
    scm = SCM(
        variables=[A, B, C],
        noise_distribution="gaussian",
        noise_mode="multiplicative",
        noise_args=[0, 1],
    )

    # Add edges
    scm.add_edge(A, B)
    scm.add_edge(B, C)

    # Set mechanisms
    scm.set_function(A, "nn", mechanism_args=["FF", 3])
    # scm.set_function(A, "nn", mechanism_args=["FF", 3])
    scm.set_function(B, "nn", mechanism_args=["FF", 10, 5])
    scm.set_function(C, "linear")

    # Sample noise variables
    scm.sample_noise_variables()

    # Compute variables
    scm.compute_variable(C)

    # Print values
    print(f"A: {A.value}")
    print(f"B: {B.value}")
    print(f"C: {C.value}")


def example_discrete_tabular_scm():
    """Discrete SCM with Tabular Mechanism"""
    # Define variables
    X = Variable(name="X", variable_type="discrete", noise_regions=[1.0])
    Y = Variable(name="Y", variable_type="discrete", noise_regions=[1.0])
    Z = Variable(name="Z", variable_type="discrete", noise_regions=[1.0])

    # Initialize SCM
    scm = SCM(
        variables=[X, Y, Z],
        noise_distribution="uniform",
        noise_mode="additive",
        noise_args=[0, 1],
    )

    # Add edges
    scm.add_edges([(X, Z), (Y, Z)])

    # Set mechanism for Z using a tabular function
    # Incomplete mechanisms but you know that U_Z will be 0 because of the noise region
    mechanism_args = [
        ([(0, 0, 0)], 1),
        ([(0, 1, 0), (1, 0, 0)], 2),
        ([(1, 1, 0)], 3),
    ]
    scm.set_function(Z, "tabular", mechanism_args=mechanism_args)

    scm.sample_noise_variables()
    # Assign values to X and Y (Intervention)
    X.value = 1
    Y.value = 1
    # Compute Z
    scm.compute_variable(Z)

    # Print values
    print(f"X: {X.value}")
    print(f"Y: {Y.value}")
    print(f"Z: {Z.value}")


def example_gaussian_mixture_scm():
    """SCM with Gaussian Mixture Noise"""
    # Define variables
    D = Variable(name="D", variable_type="continuous")
    E = Variable(name="E", variable_type="continuous")

    # Initialize SCM
    scm = SCM(
        variables=[D, E],
        noise_distribution="gaussian-mixture",
        noise_mode="additive",
        noise_args=[
            -2,
            1,
            0.3,
            2,
            1,
            0.7,
        ],  # [mean1, std1, weight1, mean2, std2, weight2]
    )

    # Add edge
    scm.add_edge(D, E)

    # Set mechanisms
    scm.set_function(D, "linear")
    scm.set_function(E, "linear")

    # Sample noise variables
    scm.sample_noise_variables()

    # Compute variables
    scm.compute_variable(E)

    # Print values
    print(f"D: {D.value}")
    print(f"E: {E.value}")


# Run the examples
if __name__ == "__main__":
    print("Example 1: Linear SCM with Additive Noise")
    example_linear_scm()
    print("Example 2: SCM with Neural Network Mechanism and Multiplicative Noise")
    example_nn_scm()
    print("Example 3: Discrete SCM with Tabular Mechanism")
    example_discrete_tabular_scm()
    print("Example 4: SCM with Gaussian Mixture Noise")
    example_gaussian_mixture_scm()
