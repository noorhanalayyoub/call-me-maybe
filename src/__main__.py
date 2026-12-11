import json
import os
import sys
from typing import Any, Dict, List
from .models import load_def, load_prompts
from .parse import Parse
from .vocab_mapping import vocab_mapping
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from .constrained_decoding import (
    answer_checking,
    build_number_vocab,
    build_prompt,
    build_string_vocab,
    fill_params,
)


def write_results(path: str, results: List[Dict[str, Any]]) -> None:
    """Write the results as a JSON list, creating the folder if needed.

    Args:
        path: Where to write the output file.
        results: One {"prompt", "name", "parameters"} dict per prompt.

    Raises:
        OSError: If the folder or the file cannot be created.
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)


def main() -> int:
    """Load the inputs and the model, process every prompt, save results.

    A prompt that fails is reported and skipped, so one bad prompt does
    not stop the others.

    Returns:
        0 on success, 1 if the inputs, the model or the output file
        cannot be handled.
    """
    args = Parse.from_cli()

    try:
        definitions = load_def(args.functions_definition)
        loaded_prompts = load_prompts(args.input)
        predefined_functions = [definition.name for definition in definitions]
        prompts = [item.prompt for item in loaded_prompts]
    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    try:
        model = Small_LLM_Model()
        token_to_id, id_to_token = vocab_mapping(model)
        nv = build_number_vocab(token_to_id)
        sv = build_string_vocab(token_to_id)
    except Exception as e:
        print(f"Error: cannot load the model: {e}", file=sys.stderr)
        return 1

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

        except Exception as e:
            # one bad prompt must not stop the whole run
            print(f"{prompt!r}: failed: {e}")
            continue

        print(f"{prompt!r} -> {name} {params}")
        results.append({"prompt": prompt, "name": name, "parameters": params})

    output_path = args.output
    try:
        write_results(output_path, results)
    except OSError as e:
        print(f"Error: cannot write {output_path}: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {len(results)}/{len(prompts)} results to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
