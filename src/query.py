from typing import List, Dict, Any
from variable import Variable
from constants import QueryType
from utils import ensure_list


class Query:
    def __init__(
        self,
        query_type: QueryType,
        vars: Dict[str, List[Variable]],
        vars_values: Dict[str, Any] = {},
    ):
        """
        Args:
            query_type
            vars:
                dictionary from variable "label" to variable object.
                The labels are used to identify the different positions in each query.
                For the different queries see below. e.g. "T" is a label for treatment.
                vars_values: dictionary that maps any labels to set values.
                Any variable not set to any value won't have a key in this dict
                (e.g. Y in ATE - left side of an expectation).
                Counterfactuals aren't implemented yet but probably in that case the variable value
                will include the noise variable values.
                Note that the variable.value has nothing to do with the provided values.
                The variable.value will be reset once we sample once, the provided value
                is what we want to use in the query to estimate it.
        """
        assert query_type in QueryType, f"Invalid query type {query_type}"
        self.type = query_type
        self.vars = vars
        self.vars_values = vars_values

    def __str__(self) -> str:
        """
        Write the query in a human readable form ready for printing
        TODO: HANDLE IF VARIABLE HAS BATCH DIMENSION, PRINT SEPARATE QUERIES
        """
        if self.type == QueryType.CONDITIONAL:
            # P(Y | X)
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            X_vars = ", ".join(str(v) for v in self.vars.get("X", []))
            Y_value = self.vars_values["Y"]
            X_value = self.vars_values["X"]
            return f"P({Y_vars}={Y_value} | {X_vars}={X_value})"
        elif self.type == QueryType.ATE:
            # E[Y | do(T=T1)] - E[Y | do(T=T0)]
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            T_vars = ", ".join(str(v) for v in self.vars.get("T", []))
            T_values = self.vars_values.get("T", [1, 0])
            return f"E[{Y_vars} | do({T_vars}={T_values[0]})] - E[{Y_vars} | do({T_vars}={T_values[1]})]"
        elif self.type == QueryType.CATE:
            # E[Y | do(T=T1), X] - E[Y | do(T=T0, X)]
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            T_vars = ", ".join(str(v) for v in self.vars.get("T", []))
            X_vars = ", ".join(str(v) for v in self.vars.get("X", []))
            T_values = self.vars_values.get("T", [1, 0])
            X_value = self.vars_values["X"]
            return f"E[{Y_vars} | do({T_vars}={T_values[0]}), {X_vars}={X_value}] - E[{Y_vars} | do({T_vars}={T_values[1]}), {X_vars}={X_value}]"
        elif self.type == QueryType.ITE:
            # TODO Y_i(T=1) - Y_i(T=0)
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            return f"{Y_vars}(T=1) - {Y_vars}(T=0)"
        elif self.type == QueryType.CTF_TE:
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            T_vars = ", ".join(str(v) for v in self.vars.get("T", []))
            V_F_vars = ", ".join(str(v) for v in self.vars.get("V_F", []))
            T_values = self.vars_values.get("T", [1, 0])
            V_F_value = self.vars_values["V_F"]
            return (
                f"P({Y_vars}_{{do({T_vars}={T_values[0]})}} | {V_F_vars}={V_F_value}) - "
                f"P({Y_vars}_{{do({T_vars}={T_values[1]})}} | {V_F_vars}={V_F_value})"
            )
        elif self.type == QueryType.CTF_DE:
            # TODO
            # [Y(M_S, S') - Y(M_S', S')]_{S}
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            S_vars = ", ".join(str(v) for v in self.vars.get("S", []))
            M_vars = ", ".join(str(v) for v in self.vars.get("M", []))
            return f"[{Y_vars}(M_{S_vars}, S') - {Y_vars}(M_{S_vars}', S')]"
        elif self.type == QueryType.CTF_IE:
            # TODO
            # [Y(M_S', S) - Y(M_S', S')]_{S}
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            S_vars = ", ".join(str(v) for v in self.vars.get("S", []))
            M_vars = ", ".join(str(v) for v in self.vars.get("M", []))
            return f"[{Y_vars}(M_{S_vars}', S) - {Y_vars}(M_{S_vars}', S')]"
        else:
            return "Unknown Query Type"

    # Factory methods for creating queries
    @classmethod
    def createL1Conditional(
        cls, Y: List[Variable], X: List[Variable], Y_value: Any, X_value: Any
    ) -> "Query":
        Y, X, Y_value, X_value = ensure_list(Y, X, Y_value, X_value)
        vars: Dict[str, List[Variable]] = {"Y": Y, "X": X}
        vars_values: Dict[str, Any] = {"Y": Y_value, "X": X_value}
        return cls(QueryType.CONDITIONAL, vars, vars_values)

    @classmethod
    def createL2ATE(
        cls, Y: List[Variable], T: List[Variable], T1_value: Any, T0_value: Any
    ) -> "Query":
        Y, T, T1_value, T0_value = ensure_list(Y, T, T1_value, T0_value)
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T}
        vars_values: Dict[str, Any] = {"T": (T1_value, T0_value)}
        return cls(QueryType.ATE, vars, vars_values)

    @classmethod
    def createL2CATE(
        cls,
        Y: List[Variable],
        T: List[Variable],
        X: List[Variable],
        T1_value: Any,
        T0_value: Any,
        X_value: Any,
    ) -> "Query":
        Y, T, X, T1_value, T0_value, X_value = ensure_list(
            Y, T, X, T1_value, T0_value, X_value
        )
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T, "X": X}
        vars_values: Dict[str, Any] = {"T": (T1_value, T0_value), "X": X_value}
        return cls(QueryType.CATE, vars, vars_values)

    @classmethod
    def createL2ITE(cls, Y: List[Variable], T: List[Variable]) -> "Query":
        Y, T = ensure_list(Y, T)
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T}
        return cls(QueryType.ITE, vars)

    @classmethod
    def createL3CtfDE(
        cls, Y: List[Variable], S: List[Variable], M: List[Variable]
    ) -> "Query":
        Y, S, M = ensure_list(Y, S, M)
        vars: Dict[str, List[Variable]] = {"Y": Y, "S": S, "M": M}
        return cls(QueryType.CTF_DE, vars)

    @classmethod
    def createL3CtfIE(
        cls, Y: List[Variable], S: List[Variable], M: List[Variable]
    ) -> "Query":
        Y, S, M = ensure_list(Y, S, M)
        vars: Dict[str, List[Variable]] = {"Y": Y, "S": S, "M": M}
        return cls(QueryType.CTF_IE, vars)

    @classmethod
    def createL3CtfSE(cls, Y: List[Variable], S: List[Variable]) -> "Query":
        Y, S = ensure_list(Y, S)
        vars: Dict[str, List[Variable]] = {"Y": Y, "S": S}
        return cls(QueryType.CTF_TE, vars)

    @classmethod
    def createL3CtfTE(
        cls,
        Y: List[Variable],
        T: List[Variable],
        V_F: List[Variable],
        T1_value: Any,
        T0_value: Any,
        V_F_value: List[Any],
        Y_value: Any,
    ) -> "Query":
        """
        Creates a Level 3 Counterfactual Total Effect (Ctf-TE) query.
        """
        Y, T, V_F, T1_value, T0_value, V_F_value, Y_value = ensure_list(
            Y, T, V_F, T1_value, T0_value, V_F_value, Y_value
        )
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T, "V_F": V_F}
        vars_values: Dict[str, Any] = {
            "T": (T1_value, T0_value),
            "V_F": V_F_value,
            "Y": Y_value,  # Target value of Y
        }
        return cls(QueryType.CTF_TE, vars, vars_values)


if __name__ == "__main__":
    Y = [Variable(name="Y")]
    X = [Variable(name="X")]

    query = Query.createL1Conditional(Y=Y, X=X)
    print(query)  # Outputs: P(Y | X)
