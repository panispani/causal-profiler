from typing import List, Dict
from variable import Variable
from enum import Enum


class QueryType(Enum):
    """
    Enum of the different types of queries
    """

    L1_CONDITIONAL = 1
    L2_ATE = 2
    L2_CATE = 3
    L2_ITE = 4
    L3_CTF_DE = 5
    L3_CTF_IE = 6
    L3_CTF_SE = 7


class Query:
    def __init__(self, query_type: QueryType, vars: Dict[str, List[Variable]]):
        self.type: QueryType = query_type
        self.vars: Dict[str, List[Variable]] = vars

    def __str__(self) -> str:
        """
        Write the query in a huamn readable form ready for printing
        """
        if self.type == QueryType.L1_CONDITIONAL:
            # P(Y | T)
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            T_vars = ", ".join(str(v) for v in self.vars.get("T", []))
            return f"P({Y_vars} | {T_vars})"
        elif self.type == QueryType.L2_ATE:
            # E[Y | do(T=1)] - E[Y | do(T=0)]
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            return f"E[{Y_vars} | do(T=1)] - E[{Y_vars} | do(T=0)]"
        elif self.type == QueryType.L2_CATE:
            # E[Y | do(T), X]
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            T_vars = ", ".join(str(v) for v in self.vars.get("T", []))
            X_vars = ", ".join(str(v) for v in self.vars.get("X", []))
            return f"E[{Y_vars} | do({T_vars}), {X_vars}]"
        elif self.type == QueryType.L2_ITE:
            # Y_i(T=1) - Y_i(T=0)
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            return f"{Y_vars}(T=1) - {Y_vars}(T=0)"
        elif self.type == QueryType.L3_CTF_DE:
            # [Y(M_S, S') - Y(M_S', S')]_{S}
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            S_vars = ", ".join(str(v) for v in self.vars.get("S", []))
            M_vars = ", ".join(str(v) for v in self.vars.get("M", []))
            return f"[{Y_vars}(M_{S_vars}, S') - {Y_vars}(M_{S_vars}', S')]"
        elif self.type == QueryType.L3_CTF_IE:
            # [Y(M_S', S) - Y(M_S', S')]_{S}
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            S_vars = ", ".join(str(v) for v in self.vars.get("S", []))
            M_vars = ", ".join(str(v) for v in self.vars.get("M", []))
            return f"[{Y_vars}(M_{S_vars}', S) - {Y_vars}(M_{S_vars}', S')]"
        elif self.type == QueryType.L3_CTF_SE:
            # [Y(S) - Y(S')]_{S}
            Y_vars = ", ".join(str(v) for v in self.vars.get("Y", []))
            S_vars = ", ".join(str(v) for v in self.vars.get("S", []))
            return f"[{Y_vars}({S_vars}) - {Y_vars}({S_vars}')]"
        else:
            return "Unknown Query Type"

    # Factory methods for creating queries
    @classmethod
    def createL1Conditional(cls, Y: List[Variable], T: List[Variable]) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T}
        return cls(QueryType.L1_CONDITIONAL, vars)

    @classmethod
    def createL2ATE(cls, Y: List[Variable], T: List[Variable]) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T}
        return cls(QueryType.L2_ATE, vars)

    @classmethod
    def createL2CATE(
        cls, Y: List[Variable], T: List[Variable], X: List[Variable]
    ) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T, "X": X}
        return cls(QueryType.L2_CATE, vars)

    @classmethod
    def createL2ITE(cls, Y: List[Variable], T: List[Variable]) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "T": T}
        return cls(QueryType.L2_ITE, vars)

    @classmethod
    def createL3CtfDE(
        cls, Y: List[Variable], S: List[Variable], M: List[Variable]
    ) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "S": S, "M": M}
        return cls(QueryType.L3_CTF_DE, vars)

    @classmethod
    def createL3CtfIE(
        cls, Y: List[Variable], S: List[Variable], M: List[Variable]
    ) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "S": S, "M": M}
        return cls(QueryType.L3_CTF_IE, vars)

    @classmethod
    def createL3CtfSE(cls, Y: List[Variable], S: List[Variable]) -> "Query":
        vars: Dict[str, List[Variable]] = {"Y": Y, "S": S}
        return cls(QueryType.L3_CTF_SE, vars)


if __name__ == "__main__":
    Y = [Variable(name="Y")]
    T = [Variable(name="T")]

    query = Query.createL1Conditional(Y=Y, T=T)
    print(query)  # Outputs: P(Y | T)
