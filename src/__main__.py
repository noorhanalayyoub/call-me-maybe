import json
import os
import sys
from typing import Any, Dict, List
from .models import load_def, load_prompts
from .parse import Parse
from .vocab_mapping import vocab_mapping
from llm_sdk import Small_LLM_Model
from .constrained_decoding import (
    answer_checking,
    build_number_vocab,
    build_prompt,
    build_string_vocab,
    fill_params,
)


def write_results(path: str, results: List[Dict[str, Any]]) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)


def main() -> int:
    # NOTE: arg_parser handles its own errors since it exists on its own
    arg_parser = Parse()

    # NOTE: we get the definitions and the prompt from the files
    # we use arg_parser instead of using hard coded paths :)
    try:
        definitions = load_def(arg_parser.args.functions_definition)
        loaded_prompts = load_prompts(arg_parser.args.input)
        predefined_functions = [definition.name for definition in definitions]
        prompts = [item.prompt for item in loaded_prompts]
    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    try:
        # NOTE: we're trying to set up the model, it may fail because of the
        # network or because of file reading
        model = Small_LLM_Model()
        token_to_id, id_to_token = vocab_mapping(model)
        nv = build_number_vocab(token_to_id)
        sv = build_string_vocab(token_to_id)  # NOTE: this can't fail
    except Exception as e:
        print(f"Error: cannot load the model: {e}", file=sys.stderr)
        return 1

    # NOTE: a list to store the results so we can print them to
    # the output file
    results: List[Dict[str, Any]] = []

    for prompt in prompts:
        full_prompt = build_prompt(prompt, definitions)

        try:
            name = answer_checking(model, full_prompt, id_to_token,
                                   token_to_id, predefined_functions)
            if name is None:
                print(f"{prompt!r}: no valid function name")
                continue

            definition = next(d for d in definitions if d.name == name)
            base_text = full_prompt + name + "\nArguments as JSON:\n"
            params = fill_params(model, base_text, definition, nv, sv,
                                 token_to_id, id_to_token)

        except (NotImplementedError, ValueError, RuntimeError) as e:
            # NOTE: answer checking may throw a runtime error
            print(f"{prompt!r}: failed: {e}")
            continue
            # NOTE: meow

        print(f"{prompt!r} -> {name} {params}")
        results.append({"prompt": prompt, "name": name, "parameters": params})

    # NOTE: writing can fail too (no permission, a path that's a folder, etc)
    output_path = arg_parser.args.output
    try:
        write_results(output_path, results)
    except OSError as e:
        print(f"Error: cannot write {output_path}: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {len(results)}/{len(prompts)} results to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
