from typing import Any, Dict, List

import numpy as np

from .constants import QueryType
from .query import Query
from .scm import SCM
from .variable import Variable


class QueryEstimator:
    def __init__(self, n_samples, store_raw_data=False):
        """
        n_samples: int
            How many samples to use to estimate a query
        store_raw_data: bool
            Whether to store in the class the data used to compute a query:
            ONLY supported for interventional probabilities (used in verification)
            TODO: this is easy to extend to all queries
        """
        self.n_samples = n_samples
        self.store_raw_data = store_raw_data
        self.raw_data = {}  # Dictionary to store raw data for each query

    def reset_and_sample(self, scm: SCM, reset_noise: bool = True):
        """
        Resets the SCM values and samples noise variables if specified.
        """
        # This specifies the number of samples that the SCM should use in the batch_dimension of the variables
        scm.n_samples = self.n_samples
        scm.reset_values(reset_noise=reset_noise)
        if reset_noise:
            scm.sample_noise_variables()

    def compute_data(self, scm: SCM) -> Dict[str, np.ndarray]:
        """
        Computes all variables in the SCM and collects their values.
        """
        scm.compute_variables()
        return {var_id: var.value for var_id, var in scm.variables.items()}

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
            mask &= np.all(data[variable_id] == target_value, axis=1)
        return mask

    def clear_raw_data(self):
        """
        Clears all stored raw data.
        """
        self.raw_data = {}

    def set_store_raw_data(self, value: bool):
        """
        Sets the store_raw_data flag and clears raw data if setting to False.
        """
        if not value and self.store_raw_data:
            self.clear_raw_data()
        self.store_raw_data = value

    def evaluate_ATE(self, scm: SCM, query: Query):
        """
        Evaluates the Average Treatment Effect (ATE).
        """
        self.reset_and_sample(scm)

        # Do(T1)
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"][0])
        data_t1 = self.compute_data(scm)
        scm.remove_interventions(query.vars["T"])

        # Do(T0)
        self.reset_and_sample(scm, reset_noise=False)
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"][1])
        data_t0 = self.compute_data(scm)

        # Remove intervention otherwise the variable will never be able to be reset.
        scm.remove_interventions(query.vars["T"])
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
        mask = self.filter_data(data, query.vars["X"], query.vars_values["X"])

        if not np.any(mask):
            return np.nan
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
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"][0])
        data_t1 = self.compute_data(scm)
        mask_t1 = self.filter_data(data_t1, query.vars["X"], query.vars_values["X"])
        if not np.any(mask_t1):
            scm.remove_interventions(query.vars["T"])
            return np.nan
        Y_variable_id = query.vars["Y"][0].name
        avg_t1 = np.nanmean(data_t1[Y_variable_id][mask_t1])
        scm.remove_interventions(query.vars["T"])

        # Do(T0) and filter by X
        self.reset_and_sample(scm, reset_noise=False)
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"][1])
        data_t0 = self.compute_data(scm)
        mask_t0 = self.filter_data(data_t0, query.vars["X"], query.vars_values["X"])
        if not np.any(mask_t0):
            scm.remove_interventions(query.vars["T"])
            return np.nan
        avg_t0 = np.nanmean(data_t0[Y_variable_id][mask_t0])

        # Remove intervention otherwise the variable will never be able to be reset.
        scm.remove_interventions(query.vars["T"])
        # Compute CATE
        return avg_t1 - avg_t0

    def compute_counterfactuals(
        self, scm: SCM, exogenous_realizations: Dict[str, Any], target_variable_id: str
    ):
        """
        Computes the target variable given exogenous realizations.
        """
        # Set the exogenous variables to the stored exogenous realizations
        for noise_var_name, values in exogenous_realizations.items():
            noise_var = scm.variables[noise_var_name]
            noise_var.value = values  # Set values for all samples

        # Reset variable values except noise variables
        scm.reset_values(reset_noise=False)
        # Compute variables
        scm.compute_variables()
        # Get the target variable values
        target_values = scm.variables[target_variable_id].value
        return target_values

    def evaluate_CTF_TE(self, scm: SCM, query: Query):
        """
        Evaluates the Counterfactual Total Effect (Ctf-TE).
        """

        # Temporarily store and restore the n_samples because it might change
        # depending on how many samples the QueryEstimator uses
        scm_samples = scm.n_samples

        # Step 1: Sample N observations from the original SCM
        self.reset_and_sample(scm)
        data = self.compute_data(scm)

        # Step 2: Keep observations where V_F = v_F and store exogenous realizations
        V_F_variables = query.vars["V_F"]
        V_F_values = query.vars_values["V_F"]
        mask = self.filter_data(data, V_F_variables, V_F_values)
        # If no observations match, return NaN or handle appropriately
        if not np.any(mask):
            return np.nan

        # Store exogenous realizations (noise variables) for the matching observations
        exogenous_realizations = {}
        for noise_var_name in scm.noise_variables:
            noise_var = scm.variables[noise_var_name]
            exogenous_realizations[noise_var_name] = noise_var.value[mask]
        # Shrink SCM to only consider the masked examples
        scm.n_samples = np.sum(mask)

        # Target Y variable and target Y value
        Y_variable_id = query.vars["Y"][0].name
        target_y_value = query.vars_values["Y"][0]

        # Step 3: Modify the SCM with the intervention do(T=t)
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"][0])
        # Step 4: Compute Y under the intervention do(T=t) using exogenous realizations
        Y_values_t = self.compute_counterfactuals(
            scm, exogenous_realizations, Y_variable_id
        )
        # No need to remove intervention because we intervene on the same variable again

        # Step 5: Compute P(y_{do(T=t)} | V_F = v_F)
        P_t = np.mean(Y_values_t == target_y_value)

        # Step 6: Repeat steps 3 to 5 with do(T=c)
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"][1])
        Y_values_c = self.compute_counterfactuals(
            scm, exogenous_realizations, Y_variable_id
        )
        P_c = np.mean(Y_values_c == target_y_value)

        # Restore SCM to original sample size
        scm.n_samples = scm_samples
        # Remove intervention otherwise the variable will never be able to be reset.
        scm.remove_interventions(query.vars["T"])
        # Step 7: Return the difference
        return P_t - P_c

    def evaluate_interventional_prob(self, scm: SCM, query: Query):
        """
        Evaluates the probability of Y=y under the intervention do(T=t) and conditioned on X=x.
        P(Y=y | do(T=t), X=x)
        """
        self.reset_and_sample(scm)

        # Apply intervention do(T=t)
        scm.do_hard_interventions(query.vars["T"], query.vars_values["T"])
        data = self.compute_data(scm)

        # Filter by X=x
        mask = self.filter_data(data, query.vars["X"], query.vars_values["X"])
        if not np.any(mask):
            scm.remove_interventions(query.vars["T"])
            return np.nan

        # Compute probability of Y=y given the intervention and conditioning
        Y_variable_id = query.vars["Y"][0].name
        Y_value = query.vars_values["Y"][0]
        Y_values = data[Y_variable_id][mask]

        # Store raw data if requested
        if self.store_raw_data:
            # Store only the latest data with a simple key
            query_key = f"{Y_variable_id}_{Y_value}"
            self.raw_data[query_key] = {
                "Y_values": Y_values,
                "Y_variable_id": Y_variable_id,
                "Y_value": Y_value,
            }

        # Remove the intervention otherwise the variable will never be able to be reset
        scm.remove_interventions(query.vars["T"])

        # For discrete variables, compute the probability
        return np.mean(Y_values == Y_value)

    def evaluate_query(self, scm: SCM, query: Query):
        if query.type == QueryType.ATE:
            return self.evaluate_ATE(scm, query)
        elif query.type == QueryType.CONDITIONAL:
            return self.evaluate_conditional(scm, query)
        elif query.type == QueryType.CATE:
            return self.evaluate_CATE(scm, query)
        elif query.type == QueryType.CTF_TE:
            return self.evaluate_CTF_TE(scm, query)
        elif query.type == QueryType.INTERVENTIONAL_PROB:
            return self.evaluate_interventional_prob(scm, query)
        else:
            raise ValueError(f"Unsupported query type {query.type}")
