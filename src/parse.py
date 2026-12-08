"""Command-line arguments of the program."""

import argparse

from pydantic import BaseModel, ConfigDict


class Parse(BaseModel):
    """Paths given on the command line, validated by pydantic.

    Attributes:
        functions_definition: JSON file with the available functions.
        input: JSON file with the prompts to process.
        output: JSON file where the results are written.
    """

    model_config = ConfigDict(extra="forbid")

    functions_definition: str
    input: str
    output: str

    @classmethod
    def from_cli(cls) -> "Parse":
        """Read the arguments from the command line.

        argparse handles its own errors: on an unknown or malformed
        argument it prints the usage and exits with status 2.

        Returns:
            The parsed paths, with defaults for the ones not given.
        """
        parser = argparse.ArgumentParser(
            description="Translate prompts into function calls "
                        "using constrained decoding.",
        )
        parser.add_argument(
            "--functions_definition",
            default="data/input/functions_definition.json",
        )
        parser.add_argument(
            "--input",
            default="data/input/function_calling_tests.json",
        )
        parser.add_argument(
            "--output",
            default="data/output/function_calling_results.json",
        )
        return cls(**vars(parser.parse_args()))
