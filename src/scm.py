from typing import List, Tuple, Any, Optional, Dict, Set
import numpy as np
from functools import wraps, reduce
import torch
import torch.nn as nn
from variable import Variable
import operator
from constants import NoiseDistribution, NoiseMode, VariableType


class SCM:
    def __init__(
        self,
        variables: List[Variable] = None,
        noise_distribution: str = NoiseDistribution.GAUSSIAN,
        noise_mode: NoiseMode = NoiseMode.ADDITIVE,
        noise_args: List[Any] = None,
    ):
        self.noise_distribution = noise_distribution
        self.noise_mode = noise_mode
        self.noise_args = noise_args if noise_args is not None else []
        self.parents: Dict[Variable, List[Variable]] = {}
        self.children: Dict[Variable, List[Variable]] = {}
        # From variable to its function
        self.mechanisms: Dict[Variable, Any] = {}
        self.noise_variables: List[Variable] = []

        # Add variables and their noise variables
        self.variables = []
        for var in variables:
            self.add_variable(var)

    def add_variable(self, variable: Variable):
        """
        Add a variable to the SCM. All non-exogenous variables immediately get an exogenous parent.

        Args:
            variable: The variable to add
        """
        self.variables.append(variable)
        self.parents[variable] = []
        self.children[variable] = []

        if not variable.exogenous:
            # Create a exogenous variable for this variable
            noise_var = Variable(
                name=f"U_{variable.name}",
                dimensionality=variable.dimensionality,
                exogenous=True,
                variable_type=variable.variable_type,
                noise_regions=variable.noise_regions,
            )
            self.variables.append(noise_var)

            # Update the adjacency lists
            self.parents[variable] = [noise_var]
            self.parents[noise_var] = []
            self.children[noise_var] = [variable]
            self.children[variable] = []
            self.noise_variables.append(noise_var)

    def add_edge(self, from_variable: Variable, to_variable: Variable):
        """
        Add a directed edge from one variable (from_variable) to another (to_variable)
        Both variables need to be part of the graph.
        It's possible that either variable is exogenous but it's not adviced to add an edge from an endogenous to an exogenous variable.

        Args:
            from_variable: variable where the edge starts from.
            to_variable: variable where the edges ends at.
        """
        # Assert that variables are part of this graph
        assert (
            from_variable in self.parents and from_variable in self.children
        ), "from_variable isn't part of the SCM"
        assert (
            to_variable in self.parents and to_variable in self.children
        ), "to_variable isn't part of the SCM"

        self.parents[to_variable].append(from_variable)
        self.children[from_variable].append(to_variable)

    def add_edges(self, edges: List[Tuple[Variable, Variable]]):
        """
        Add edges between a list of variables.

        Args:
            edges: List of pairs of variables. For each pair (a, b) the function adds a directed edge from a to b
        """
        for from_variable, to_variable in edges:
            self.add_edge(from_variable, to_variable)

    def set_function(
        self,
        variable: Variable,
        mechanism_family: str,
        mechanism_args: List[Any] = None,
    ):
        """
        Set the mechanism that produces a variable that is already in the SCM. Provide the function family and the arguments of the mechanism.

        variable: the variable in question. All the variable's parents
            will be automatically read from the SCM
        mechanism_family: one of 'linear', 'nn', 'tabular'
        mechanism_args:
            - 'nn': first value specifies 'FF' or 'RNN', rest is dimensions of intermediate layers
            - 'linear': none
            - 'tabular': List every single case as a List[Tuple[List[Tuple], Any]]
                For example:
                mechanism_args=[
                    ([(0, 0)], 1),  # Z = 1 when X = 0 and Y = 0
                    ([(0, 1), (1, 0)], 2),  # Z = 2 when (X, Y) is either (0, 1) or (1, 0)
                    ([(1, 1)], 1)   # Z = 1 when X = 1 and Y = 1
                ]
        """

        def add_additive_or_multiplicative_noise(dotproduct, exogenous_inputs):
            if dotproduct == None:
                if self.noise_mode == "additive":
                    dotproduct = 0
                else:
                    dotproduct = 1

            if self.noise_mode == "additive":
                total_noise = sum(
                    noise_variable.value for noise_variable in exogenous_inputs
                )
                return dotproduct + total_noise
            elif self.noise_mode == "multiplicative":
                total_noise = reduce(
                    operator.mul,
                    (noise_variable.value for noise_variable in exogenous_inputs),
                    1,
                )
                return dotproduct * total_noise
            elif self.noise_mode == "tabular":
                raise NotImplementedError("This could potentially make sense?")
            else:
                raise ValueError(f"Invalid noise mode {self.noise_mode}")

        if function_family == "linear":
            inputs = self.parents[variable]
            exogenous_inputs = [var for var in inputs if var.exogenous]
            endogenous_inputs = [var for var in inputs if not var.exogenous]
            endogenous_input_dim = sum(var.dimensionality for var in endogenous_inputs)
            output_dim = variable.dimensionality
            # Random weights
            weights = np.random.randn(output_dim, endogenous_input_dim)
            bias = np.random.randn(output_dim)

            def linear_function():
                variable_values = [
                    getattr(item, "value", item) for item in endogenous_inputs
                ]
                dotproduct = None
                if len(variable_values) != 0:
                    x = np.concatenate(variable_values)
                    dotproduct = np.dot(weights, x) + bias
                return add_additive_or_multiplicative_noise(
                    dotproduct, exogenous_inputs
                )

            self.mechanisms[variable] = linear_function

        elif function_family == "nn":
            if mechanism_args is None or len(mechanism_args) < 1:
                raise ValueError(
                    "Mechanism arguments must specify network type and layer dimensions"
                )
            network_type = mechanism_args[0]
            layer_dims = mechanism_args[1:]
            # The last layer dimension is equal to the variable's dimensionality
            output_dim = variable.dimensionality
            # Input layer dimension is sum of dimensionalities of endogenous variables
            inputs = self.parents[variable]
            exogenous_inputs = [var for var in inputs if var.exogenous]
            endogenous_inputs = [var for var in inputs if not var.exogenous]
            input_dim = sum(var.dimensionality for var in endogenous_inputs)
            # The layer_dims should specify the dimensions of intermediate layers
            layer_sizes = [input_dim] + layer_dims + [output_dim]
            # Define the neural network
            if input_dim == 0:

                def nn_function():
                    return add_additive_or_multiplicative_noise(None, exogenous_inputs)

                self.mechanisms[variable] = nn_function

            elif network_type == "FF":

                class NeuralNet(nn.Module):
                    def __init__(self, layer_sizes):
                        super(NeuralNet, self).__init__()
                        layers = []
                        for i in range(len(layer_sizes) - 1):
                            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
                            if i < len(layer_sizes) - 2:
                                layers.append(nn.ReLU())
                        self.net = nn.Sequential(*layers)

                    def forward(self, x):
                        return self.net(x)

                # Instantiate the neural network
                nn_model = NeuralNet(layer_sizes)

                # Define the function
                def nn_function():
                    variable_values = [
                        getattr(item, "value", item) for item in endogenous_inputs
                    ]
                    x = torch.tensor(
                        np.concatenate(variable_values), dtype=torch.float32
                    )
                    with torch.no_grad():
                        output = nn_model(x)
                    return add_additive_or_multiplicative_noise(
                        output.numpy(), exogenous_inputs
                    )

                self.mechanisms[variable] = nn_function

            else:
                raise NotImplementedError(
                    f"Network type '{network_type}' is not implemented."
                )
        elif function_family == "tabular":
            inputs = self.parents[variable]
            exogenous_inputs = [var for var in inputs if var.exogenous]
            endogenous_inputs = [var for var in inputs if not var.exogenous]

            def tabular_function():
                input_combo = [
                    getattr(item, "value", item)
                    for item in endogenous_inputs + exogenous_inputs
                ]
                input_combo = tuple(input_combo)
                for combinations, output_value in mechanism_args:
                    if input_combo in combinations:
                        return output_value

            mechanism_args: List[Tuple[Set[Tuple], Any]] = [
                (set(tuples), value) for tuples, value in mechanism_args
            ]
            self.mechanisms[variable] = tabular_function

        else:
            raise ValueError(f"Unknown function family: {function_family}")

    def sample_noise_variable(self, noise_variable: Variable):
        """
        Sample value for the noise_variable provided. This has to be an exogenous variable.

        Args:
            noise_variable: The exogenous variable to be sampled.
        """
        assert (
            noise_variable.exogenous
        ), f"To sample a noise variable, it must be exogenous but {noise_variable} isn't"
        # Assign value to noise_variable.value based on self.noise_distribution and self.noise_args
        if self.noise_distribution == NoiseDistribution.UNIFORM:
            # noise_args: [low, high]
            low, high = self.noise_args
            noise_variable.value = np.random.uniform(
                low, high, noise_variable.dimensionality
            )
        elif self.noise_distribution == NoiseDistribution.GAUSSIAN:
            # noise_args: [mean, std]
            mean, std = self.noise_args
            noise_variable.value = np.random.normal(
                mean, std, noise_variable.dimensionality
            )
        elif self.noise_distribution == NoiseDistribution.GAUSSIAN_MIXTURE:
            # noise_args: [mean1, std1, weight1, mean2, std2, weight2, ...]
            means = self.noise_args[::3]
            stds = self.noise_args[1::3]
            weights = self.noise_args[2::3]
            weights = np.array(weights)
            weights /= weights.sum()  # Normalize weights
            # Choose one component randomly according to weights
            component = np.random.choice(len(weights), p=weights)
            mean = means[component]
            std = stds[component]
            noise_variable.value = np.random.normal(
                mean, std, noise_variable.dimensionality
            )
        else:
            raise ValueError(f"Unknown noise type: {self.noise_distribution}")

        if noise_variable.variable_type == VariableType.DISCRETE:
            assert (
                noise_variable.noise_regions is not None
                and len(noise_variable.noise_regions) > 0
            ), "Discrete noise variables need regions"

            noise_variable.value = sum(
                all(noise_variable.value > region)
                for region in noise_variable.noise_regions
            )

    def sample_noise_variables(self):
        """
        Sample all noise (exogenous) variables of the SCM.
        To sample a new datapoint using the SCM one typically starts by sampling all the noise values (this function) and then propagating them with the mechanisms to the whole graph, by calling compute_variables
        """
        for noise_var in self.noise_variables:
            self.sample_noise_variable(noise_var)

    def compute_variable(self, variable: Variable):
        """
        Compute the value of the provided variable. This is called after the ancestor (or all) exogenous variables have been sampled. The values are then propagated to compute the value of this variable. Even if there is a value in this variable, it will be recomputed on subsequent calls.

        Args:
            variable: variable who's value is to be computed
        """
        # If variable is exogenous, its value is already assigned
        if variable.exogenous:
            return variable.value
        # Get the function
        func = self.mechanisms.get(variable)
        if func is None:
            raise ValueError(f"Function not set for variable {variable.name}")
        # Get input variables
        input_vars = self.parents[variable]
        # Compute the values of input variables
        for var in input_vars:
            # Exogenous variables are sampled not computed from others
            if not var.exogenous:
                if var.value is None:
                    self.compute_variable(var)
        # Compute the value of the variable
        variable.value = func()
        return variable.value

    def compute_variables(self):
        """
        Compute the values of all variables. This is usually called after  all the noise variables have been sampled with sample_noise_variables. This function then propagates their values to the entire SCM using the mechanisms and computes the values of all variables.
        """
        # Forward compute all variables in SCM, assume sample_noise_variables was called
        # Loop through each variable and compute its value
        for var in self.variables:
            # If not already computed
            if var.value is None:
                self.compute_variable(var)

    def reset_values(self):
        """
        Clean the value of all variables of the SCM.
        """
        for var in self.variables:
            var.value = None
