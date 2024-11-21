from typing import List, Dict, Optional, Any
from constants import VariableType


class Variable:
    def __init__(
        self,
        name: str,
        value: Optional[Any] = None,
        dimensionality: int = 1,
        exogenous: bool = False,
        variable_type: VariableType = VariableType.CONTINUOUS,
        # Noise_regions default the noise variable to be integer with no bounds
        # Specify bounds from 0 to 1 to indicate a categorical variable
        noise_regions: Optional[List[float]] = None,
    ):
        if not isinstance(name, str):
            raise TypeError("Variable name should be a string")
        if value is not None and not isinstance(value, (int, float, complex)):
            raise TypeError("Variable value should be a number")
        if not isinstance(dimensionality, int):
            raise TypeError("Variable dimensionality should be an integer")
        if not variable_type in ["discrete", "continuous"]:
            raise ValueError("Variable type has to be either Discrete or Continuous")

        self.name: str = name
        self.value: Optional[Any] = value
        self.dimensionality: int = dimensionality
        self.exogenous = exogenous
        self.variable_type = variable_type
        if self.variable_type == VariableType.DISCRETE:
            if len(noise_regions) > 0 and not isinstance(noise_regions[0], list):
                self.noise_regions = [[region] for region in noise_regions]
            else:
                self.noise_regions = noise_regions
        else:
            self.noise_regions = None

    def __repr__(self) -> str:
        return f"Variable(name={self.name}, value={self.value}, dimensionality={self.dimensionality}, exogenous={self.exogenous}, variable_type={self.variable_type})"

    def __str__(self) -> str:
        if self.value is not None:
            return f"{self.name}={self.value}"
        else:
            return self.name
