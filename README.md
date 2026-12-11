*This activity has been created as part of the 42 curriculum by nalayyou*

# Call Me Maybe

## Description

This project introduces function calling in large language models (LLMs). It reads
natural-language requests and a JSON file describing available functions, then asks a
small LLM to select the most appropriate function and generate its typed parameters.

The implementation uses constrained decoding instead of relying on the model to
produce valid structured output by itself. It works with the provided `llm_sdk` and
the Qwen3-0.6B model. Results are written as JSON objects containing the original
prompt, the selected function name, and its parameters.

### Concepts

- **AI:** A broad field of computer science focused on systems that perform tasks
  associated with human intelligence.
- **Machine learning:** Finding a function that maps inputs to outputs from data,
  rather than from only explicit rules.
- **LLM:** A large language model predicts the next token based on the preceding
  context.
- **Tokens:** The smaller units into which input and output text is converted.
- **Embeddings:** Vector representations that capture relationships between tokens.
- **Logits:** Scores produced by the model for each possible next token. Higher scores
  indicate more preferred tokens.

## Instructions

Install the dependencies and create the project environment with:

```sh
uv sync
```

Run the program with the bundled input files:

```sh
uv run python -m src
```

The default input files are `data/input/functions_definition.json` and
`data/input/function_calling_tests.json`. The default output is
`data/output/function_calling_results.json`. Custom paths can be provided with:

```sh
uv run python -m src \
  --functions_definition path/to/functions_definition.json \
  --input path/to/input.json \
  --output path/to/results.json
```

The Makefile also provides `make install`, `make run`, `make debug`, `make clean`,
and `make lint` commands.

## Algorithm explanation

1. The input JSON files are loaded and validated with Pydantic models. Function
   definitions contain the function name, description, parameter types, and return
   type.
2. The model vocabulary is loaded through the public `llm_sdk` API and mapped in both
   directions between token text and token IDs.
3. A prompt is built from the request and the available function definitions. Function
   selection is constrained to prefixes of the known function names. At each step,
   the model's logits are compared only for tokens that can continue a valid name.
4. Once a function is selected, each parameter is generated according to its declared
   type:
   - numbers allow digits, an optional minus sign, a decimal point when appropriate,
     and valid stopping tokens;
   - strings allow content tokens while excluding quotes, backslashes, and line breaks
     that could break the JSON string;
   - booleans are constrained to the prefixes of `true` and `false`.
5. The generated values are collected in the definition's parameter order and the
   complete result list is serialized with Python's JSON encoder.

At every generation step, the implementation chooses the highest-scoring token from
the allowed set. This prevents invalid token choices while still using the LLM's
logits to make the selection.

## Design decisions

- Function definitions and prompts are data-driven, so the implementation does not
  hardcode the bundled examples.
- Pydantic models use `extra="forbid"` to reject unexpected fields in input data.
- The vocabulary is read from the model rather than reconstructed manually, which
  keeps token IDs aligned with the tokenizer.
- Each parameter type has a separate constrained generation strategy because numbers,
  strings, and booleans have different valid token sequences.
- File, model, decoding, and output errors are caught and reported without silently
  crashing the main processing loop.

## Performance analysis

The main cost is model inference: logits are requested once for each generated token.
Function names are limited to 30 decoding steps, numbers to 15, strings to 40, and
boolean generation continues only until a complete value is formed. Runtime therefore
depends mainly on the model and hardware, as well as the number and length of prompts
and parameters.

Constrained decoding improves reliability by removing invalid choices before token
selection.

Results on the bundled 11 prompts, measured on a laptop CPU (Intel i5-1235U, no GPU):

| | Result |
|---|---|
| Function name correct | 11 / 11 |
| Fully correct calls | 11 / 11 |
| Valid JSON output | always |
| Total time | about 3m30s to 4m05s, including model loading |

## Challenges faced

- Tokenizers may represent a word as several tokens or attach spaces to tokens. The
  implementation therefore compares token text against valid prefixes instead of
  assuming one token per character or word.
- Different parameter types require different stopping rules and allowed vocabularies.
  Separate generators keep those rules explicit.
- Generated model values can fail when the vocabulary cannot provide a valid
  continuation. These cases raise clear errors and are handled by the main loop.

## Testing strategy

- Run `make lint` to check the project with Flake8 and the required Mypy options.
- Run the bundled input set and verify that the output file is valid JSON.
- Check that every result contains `prompt`, `name`, and `parameters`, and that the
  parameter names and types match `functions_definition.json`.
- Test custom input and output paths, malformed or missing input files, and edge cases
  such as negative numbers, decimal numbers, empty strings, special characters, and
  functions with multiple parameters.

## Example usage

Using the default files:

```sh
uv run python -m src
```

Using explicit files:

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

For example, a request such as `What is the sum of 2 and 3?` should produce a result
with the function name `fn_add_numbers` and numeric parameters for `a` and `b`.

## Resources

- [What are LLMs](https://www.youtube.com/watch?v=UgvrrHc5BRY)
- [What is deep learning](https://www.youtube.com/watch?v=yAzPUABBkg0)
- [What does the number of parameters in LLMs indicate](https://www.youtube.com/watch?v=dPalBLlA5yQ)
- [Tokenization](https://www.youtube.com/watch?v=bNjVxUDZQfM)
- [Logits](https://www.youtube.com/watch?v=N6I1-RrbBmM)
- [Command-line argument parsing in Python](https://docs.python.org/3/howto/argparse.html#argparse-tutorial)
- [JSON syntax](https://www.w3schools.com/js/js_json_syntax.asp)
- [Regular expressions in Python](https://medium.com/swlh/understanding-regular-expressions-in-python-21410c64a6f2)

AI was used to review the README against the activity requirements and to help
organize the documentation. The implementation details and examples in this README
were checked against the project source files and input definitions.
