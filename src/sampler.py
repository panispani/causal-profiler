from typing import List, Tuple, Any, Optional, Dict, Set
import numpy as np
from functools import wraps, reduce
import torch
import torch.nn as nn
from variable import Variable
from mechanism import create_mechanism
import operator
from constants import (
    NoiseDistribution,
    NoiseMode,
    VariableDataType,
    MechanismFamily,
    QueryType,
)
from collections import deque
from space_of_interest import SpaceOfInterest
from scm import SCM
from query import Query


class Sampler:
    def __init__(self, space_of_interest: SpaceOfInterest):
        self.space_of_interest = space_of_interest
        self.n_samples = 10000  # 10k

    def evaluate_ATE(self, scm: SCM, query: Query):
        """
        Reset, sample noise, do, compute all others
        """
        scm.n_samples = self.n_samples
        scm.reset_values()
        scm.sample_noise_variables()
        # Do T1
        for variable, t1_value in zip(query.vars["T"], query.vars_values["T"][0]):
            scm.do(variable, t1_value)
        scm.compute_variables()
        data_t1 = {variable_id: [] for variable_id in scm.variables.keys()}
        for variable_id, variable in scm.variables.items():
            data_t1[variable_id].append(variable.value)
        for variable_id in data_t1:
            data_t1[variable_id] = np.concatenate(data_t1[variable_id], axis=0)

        # Do T0
        scm.reset_values(reset_noise=False)
        for variable, t0_value in zip(query.vars["T"], query.vars_values["T"][1]):
            scm.do(variable, t0_value)
        scm.compute_variables()
        data_t0 = {variable_id: [] for variable_id in scm.variables.keys()}
        for variable_id, variable in scm.variables.items():
            data_t0[variable_id].append(variable.value)
        for variable_id in data_t0:
            data_t0[variable_id] = np.concatenate(data_t0[variable_id], axis=0)

        # Average and subtract, assume Y is a single variable
        Y_variable_id = query.vars["Y"][0].name
        return np.nanmean(data_t1[Y_variable_id]) - np.nanmean(data_t0[Y_variable_id])

    def evaluate_CONDITIONAL(self, scm: SCM, query: Query):
        """
        Sample data and filter out ones not matching the conditional
        """
        # Sample data
        scm.n_samples = self.n_samples
        scm.reset_values()
        scm.sample_noise_variables()
        scm.compute_variables()
        # Collect data and concat along batch dimension
        data = {variable_id: [] for variable_id in scm.variables.keys()}
        for variable_id, variable in scm.variables.items():
            data[variable_id].append(variable.value)
        for variable_id in data:
            data[variable_id] = np.concatenate(data[variable_id], axis=0)

        # Filter data points to match the conditional, create a boolean mask over all data points
        mask = np.ones(scm.n_samples, dtype=bool)
        for variable, target_value in zip(query.vars["T"], query.vars_values["T"]):
            variable_id = variable.name
            mask &= (data[variable_id] == target_value).flatten()

        # Filter data using the mask
        filtered_data = {variable_id: data[variable_id][mask] for variable_id in data}

        # Compute the proportion or statistics for query.vars["Y"]
        # Assuming query.vars["Y"] has a single variable
        y_variable_id = query.vars["Y"][0].name
        y_values = filtered_data[y_variable_id]

        # Return a metric, e.g., mean or proportion of a specific value
        # Assuming we want the proportion of a specific value (e.g., query.vars_values["Y"][0])
        assert (
            query.vars_values.get("Y", None) is not None
        ), f"Conditional has no specified Y values {query.vars_values['Y']}"

        target_y_value = query.vars_values["Y"][0]
        proportion = np.mean(y_values == target_y_value)
        return proportion

    def evaluate_query(self, scm: SCM, query: Query):
        if query.type == QueryType.ATE:
            return self.evaluate_ATE(scm, query)
        elif query.type == QueryType.CONDITIONAL:
            return self.evaluate_CONDITIONAL(scm, query)
        else:
            # CTF: reset, sample noise, do, compute all others, resetButNoise, do2, compute all others
            raise f"Unsupported query {query}"
