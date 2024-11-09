from typing import List, Dict, Optional, Any


class Variable:
    def __init__(self, name: str, value: Optional[Any] = None):
        if not isinstance(name, str):
            raise TypeError("Variable name should be a string")
        if value is not None and not isinstance(value, (int, float, complex)):
            raise TypeError("Variable value should be a number")
        self.name: str = name
        self.value: Optional[Any] = value

    def __str__(self) -> str:
        if self.value is not None:
            return f"{self.name}={self.value}"
        else:
            return self.name
