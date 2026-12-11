"""Pydantic models for the input files, and the functions that load them."""

from typing import Dict, List
from pydantic import BaseModel, ConfigDict
import json


class Calling(BaseModel):
    """One entry of the prompts file.

    Attributes:
        prompt: The natural-language request to translate.
    """

    model_config = ConfigDict(extra="forbid")
    prompt: str


class Type(BaseModel):
    """The type of a parameter or of a return value.

    Attributes:
        type: One of "string", "integer", "number" or "boolean".
    """

    model_config = ConfigDict(extra="forbid")
    type: str


class Definition(BaseModel):
    """One function the model is allowed to call.

    Attributes:
        name: The function name, e.g. "fn_add_numbers".
        description: What the function does, shown to the model.
        parameters: Each parameter name mapped to its type, in order.
        returns: The type of the return value.
    """

    model_config = ConfigDict(extra="forbid")
    name: str
    description: str
    parameters: Dict[str, Type]
    returns: Type


def load_def(path: str) -> List[Definition]:
    """Load and validate the function definitions file.

    Args:
        path: Path to a JSON file containing a list of definitions.

    Returns:
        The validated definitions, in file order.

    Raises:
        OSError: If the file cannot be opened.
        ValueError: If the file is not valid JSON, is not a list, or an
            entry does not match the Definition model.
    """
    with open(path, encoding="utf-8") as file:
        defs = json.load(file)
    if not isinstance(defs, list):
        raise ValueError(f"{path} must contain a JSON list")

    return [Definition.model_validate(item) for item in defs]


def load_prompts(path: str) -> List[Calling]:
    """Load and validate the prompts file.

    Args:
        path: Path to a JSON file containing a list of {"prompt": ...}.

    Returns:
        The validated prompts, in file order.

    Raises:
        OSError: If the file cannot be opened.
        ValueError: If the file is not valid JSON, is not a list, or an
            entry does not match the Calling model.
    """
    with open(path, encoding="utf-8") as fd:
        prompts = json.load(fd)
    if not isinstance(prompts, list):
        raise ValueError(f"{path} must contain a JSON list")

    return [Calling.model_validate(item) for item in prompts]
