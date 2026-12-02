import argparse


class Parse:
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument(
            "--functions_definition",
            default="data/input/functions_definition.json",
        )
        self.parser.add_argument(
            "--input",
            default="data/input/function_calling_tests.json",
        )
        self.parser.add_argument(
            "--output",
            default="data/output/function_calling_results.json",
        )
        self.args = self.parser.parse_args()
