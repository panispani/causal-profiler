from typing import List, Any, Dict
import numpy as np
from variable import Variable
from constants import QueryType
from scm import SCM
from query import Query


class QueryEvaluator:
    # TODO: this class could be static

    def __init__(self, n_samples):
        self.n_samples = n_samples

    def reset_and_sample(self, scm: SCM, reset_noise: bool = True):
        """
        Resets the SCM values and samples noise variables if specified.
        """
        # This specifies the number of samples that the SCM should use in the batch_dimension of the variables
        scm.n_samples = self.n_samples
        scm.reset_values(reset_noise=reset_noise)
        if reset_noise:
            scm.sample_noise_variables()

    def apply_intervention(
        self, scm: SCM, variables: List[Variable], values: List[Any]
    ):
        """
        Applies hard interventions to the specified variables.
        """
        for variable, value in zip(variables, values):
            scm.hard_intervention(variable, value)

    def compute_data(self, scm: SCM) -> Dict[str, np.ndarray]:
        """
        Computes all variables in the SCM and collects their values.
        """
        scm.compute_variables()
        data = {variable_id: [] for variable_id in scm.variables.keys()}
        for variable_id, variable in scm.variables.items():
            data[variable_id].append(variable.value)
        for variable_id in data:
            data[variable_id] = np.concatenate(data[variable_id], axis=0)
        return data

    def filter_data(
        self,
        data: Dict[str, np.ndarray],
        variables: List[Variable],
        target_values: List[Any],
    ) -> np.ndarray:
        """
        Filters data points to match specified conditions.
        """
        mask = np.ones(self.n_samples, dtype=bool)
        for variable, target_value in zip(variables, target_values):
            variable_id = variable.name
            mask &= (data[variable_id] == target_value).flatten()
        return mask

    def evaluate_ATE(self, scm: SCM, query: Query):
        """
        Evaluates the Average Treatment Effect (ATE).
        """
        self.reset_and_sample(scm)

        # Do(T1)
        self.apply_intervention(scm, query.vars["T"], query.vars_values["T"][0])
        data_t1 = self.compute_data(scm)

        # Do(T0)
        self.reset_and_sample(scm, reset_noise=False)
        self.apply_intervention(scm, query.vars["T"], query.vars_values["T"][1])
        data_t0 = self.compute_data(scm)

        # Compute ATE
        Y_variable_id = query.vars["Y"][0].name
        return np.nanmean(data_t1[Y_variable_id]) - np.nanmean(data_t0[Y_variable_id])

    def evaluate_conditional(self, scm: SCM, query: Query):
        """
        Evaluates conditional probability or statistics.
        """
        self.reset_and_sample(scm)
        data = self.compute_data(scm)

        # Filter data
        mask = self.filter_data(data, query.vars["T"], query.vars_values["T"])
        y_variable_id = query.vars["Y"][0].name
        y_values = data[y_variable_id][mask]

        # Compute proportion or mean for target Y value
        target_y_value = query.vars_values["Y"][0]
        return np.mean(y_values == target_y_value)

    def evaluate_CATE(self, scm: SCM, query: Query):
        """
        Evaluates the Conditional Average Treatment Effect (CATE).
        """
        self.reset_and_sample(scm)

        # Do(T1) and filter by X
        self.apply_intervention(scm, query.vars["T"], query.vars_values["T"][0])
        data_t1 = self.compute_data(scm)
        mask_t1 = self.filter_data(data_t1, query.vars["X"], [query.vars_values["X"]])
        Y_variable_id = query.vars["Y"][0].name
        avg_t1 = np.nanmean(data_t1[Y_variable_id][mask_t1])

        # Do(T0) and filter by X
        self.reset_and_sample(scm, reset_noise=False)
        self.apply_intervention(scm, query.vars["T"], query.vars_values["T"][1])
        data_t0 = self.compute_data(scm)
        mask_t0 = self.filter_data(data_t0, query.vars["X"], [query.vars_values["X"]])
        avg_t0 = np.nanmean(data_t0[Y_variable_id][mask_t0])

        # Compute CATE
        return avg_t1 - avg_t0

    def evaluate_query(self, scm: SCM, query: Query):
        if query.type == QueryType.ATE:
            return self.evaluate_ATE(scm, query)
        elif query.type == QueryType.CONDITIONAL:
            return self.evaluate_conditional(scm, query)
        elif query.type == QueryType.CATE:
            return self.evaluate_CATE(scm, query)
        else:
            raise ValueError(f"Unsupported query type {query.type}")
