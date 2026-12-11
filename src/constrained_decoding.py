"""Constrained decoding: generate only what keeps the output valid.

At each step the model scores every token of its vocabulary. Instead of
taking the best one overall, we take the best one among the tokens that
are allowed at that point (a prefix of a function name, a digit, ...).
"""

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import Definition


def answer_checking(model: Any, full_prompt: str,
                    id_to_token: Dict[int, str],
                    token_to_id: Dict[str, int],
                    predefined_functions: List[str]) -> Optional[str]:
    """Pick the function to call, one token at a time.

    Only tokens that continue the name of an existing function are
    allowed, so the result is always one of predefined_functions.

    Args:
        model: The loaded Small_LLM_Model.
        full_prompt: The prompt built by build_prompt.
        id_to_token: Token id to token text.
        token_to_id: Token text to token id.
        predefined_functions: The names the model may choose from.

    Returns:
        The chosen function name, or None if no valid name was reached.
    """
    answer = ""
    input_ids = model.encode(full_prompt)[0].tolist()
    for _ in range(30):
        if answer in predefined_functions:
            return answer

        values = model.get_logits_from_input_ids(input_ids)
        allowed_tokens: List[int] = []

        for function in predefined_functions:
            if not function.startswith(answer):
                continue

            remaining = function[len(answer):]
            for length in range(1, len(remaining) + 1):
                token_id = token_to_id.get(remaining[:length])

                if (token_id is not None):
                    allowed_tokens.append(token_id)

        if len(allowed_tokens) == 0:
            return None
        index = max(allowed_tokens, key=lambda token_id: values[token_id])
        answer = answer + id_to_token[index]
        input_ids.append(index)

    return answer if answer in predefined_functions else None


def build_number_vocab(token_to_id: Dict[str, int]) -> Dict[str, Any]:
    """Collect the tokens that can appear in or end a JSON number.

    Args:
        token_to_id: Token text to token id.

    Returns:
        A dict with "digits" (ids of all-digit tokens), "stops" (ids of
        tokens starting with ",", "}" or a newline), and the ids of
        "minus" and "dot".
    """
    digit_ids = {
        tid for tok, tid in token_to_id.items()
        if re.fullmatch(r"[0-9]+", tok)
    }
    stop_ids = {
        tid for tok, tid in token_to_id.items()
        if tok and tok[0] in {",", "}", "Ċ"}
    }
    return {
        "digits": digit_ids,
        "stops": stop_ids,
        "minus": token_to_id["-"],
        "dot": token_to_id["."],
    }


def generate_number(model: Any, input_ids: List[int], nv: Dict[str, Any],
                    id_to_token: Dict[int, str], is_int: bool,
                    max_len: int = 15) -> str:
    """Generate the text of a number.

    A minus is only allowed first, a dot only once and only after a digit
    (never for integers), and the number may only stop after a digit.

    Args:
        model: The loaded Small_LLM_Model.
        input_ids: The context so far; generated tokens are appended.
        nv: The vocabulary from build_number_vocab.
        id_to_token: Token id to token text.
        is_int: True for an "integer" parameter, False for "number".
        max_len: The maximum number of tokens to generate.

    Returns:
        The number as text, e.g. "-12" or "3.5".

    Raises:
        ValueError: If no digit was generated.
    """
    text = ""
    for _ in range(max_len):
        logits = model.get_logits_from_input_ids(input_ids)

        allowed = set(nv["digits"])
        last_is_digit = bool(text) and text[-1].isdigit()

        if text == "":
            allowed.add(nv["minus"])
        if last_is_digit:
            allowed |= nv["stops"]
            if not is_int and "." not in text:
                allowed.add(nv["dot"])

        best = max(allowed, key=lambda t: logits[t])
        if best in nv["stops"]:
            break

        text += id_to_token[best]
        input_ids.append(best)

    if text in ("", "-"):
        raise ValueError("model produced no digits")
    return text.rstrip(".")


def check_good_ending(token: str) -> bool:
    """Tell whether a token containing a quote can close a JSON string.

    The tokenizer often glues the closing quote to its neighbours, as in
    ')",'. Such a token is a valid ending if the part before the first
    quote is plain text, and the part after it is only what JSON allows
    after a string (",", "}", spaces, newlines).

    Args:
        token: The token text, with real spaces, newlines and tabs.

    Returns:
        True if the token can end the string.
    """
    # split at the first quote: what's before is the end of the value,
    # what's after must be something JSON allows after a closed string
    before, after = token.split('"', 1)
    for c in before:
        if c in '\\\n\t"':
            return False
    for c in after:
        if c not in ',} \n':
            return False
    return True


def build_string_vocab(token_to_id: Dict[str, int]) -> Dict[str, Set[int]]:
    """Sort the vocabulary into string content and string closers.

    Args:
        token_to_id: Token text to token id.

    Returns:
        A dict with "content" (ids of tokens that are safe inside a JSON
        string) and "closers" (ids of tokens that end it).
    """
    content: Set[int] = set()
    closers: Set[int] = set()
    for tok, tid in token_to_id.items():
        # real spaces / newlines / tabs so check_good_ending can see them
        text = tok.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
        if not text:
            continue
        if '"' in text and check_good_ending(text):
            closers.add(tid)          # tokens that end the string
        elif '"' in text or "\\" in text or any(c in text for c in "\n\tč"):
            continue                  # would break the JSON string
        else:
            content.add(tid)
    return {"content": content, "closers": closers}


def generate_string(model: Any, input_ids: List[int],
                    sv: Dict[str, Set[int]], max_len: int = 40) -> str:
    """Generate the content of a string, after its opening quote.

    At each step the best content token is compared with the best closer;
    the string ends as soon as the closer wins.

    Args:
        model: The loaded Small_LLM_Model.
        input_ids: The context so far; generated tokens are appended.
        sv: The vocabulary from build_string_vocab.
        max_len: The maximum number of tokens to generate.

    Returns:
        The string content, without quotes.
    """
    chosen: List[int] = []
    for _ in range(max_len):
        logits = model.get_logits_from_input_ids(input_ids)
        best_content = max(sv["content"], key=lambda t: logits[t])
        best_close = max(sv["closers"], key=lambda t: logits[t])

        if logits[best_close] > logits[best_content]:
            # the model wants to end the string: keep what comes before
            # the quote in the closer token (the ")" in ')",')
            leftover = str(model.decode([best_close])).split('"', 1)[0]
            return str(model.decode(chosen)) + leftover

        chosen.append(best_content)
        input_ids.append(best_content)

    return str(model.decode(chosen)) if chosen else ""


def generate_boolean(model: Any, input_ids: List[int],
                     token_to_id: Dict[str, int],
                     id_to_token: Dict[int, str]) -> bool:
    """Generate "true" or "false", one token at a time.

    Args:
        model: The loaded Small_LLM_Model.
        input_ids: The context so far; generated tokens are appended.
        token_to_id: Token text to token id.
        id_to_token: Token id to token text.

    Returns:
        The generated boolean.

    Raises:
        ValueError: If no token can continue "true" or "false".
    """
    options = ["true", "false"]
    text = ""
    while text not in options:
        logits = model.get_logits_from_input_ids(input_ids)
        allowed: List[int] = []
        for word in options:
            if not word.startswith(text):
                continue
            remaining = word[len(text):]
            for length in range(1, len(remaining) + 1):
                tid = token_to_id.get(remaining[:length])
                if tid is not None:
                    allowed.append(tid)

        if not allowed:
            raise ValueError("cannot continue boolean")

        best = max(allowed, key=lambda t: logits[t])
        text += id_to_token[best]
        input_ids.append(best)

    return text == "true"


def fill_params(model: Any, base_text: str, definition: Definition,
                nv: Dict[str, Any], sv: Dict[str, Set[int]],
                token_to_id: Dict[str, int],
                id_to_token: Dict[int, str]) -> Dict[str, Any]:
    """Generate every parameter of the chosen function, in order.

    The JSON structure (braces, keys, quotes, commas) is written by the
    program; the model only generates the values.

    Args:
        model: The loaded Small_LLM_Model.
        base_text: The prompt followed by the chosen function name.
        definition: The definition of the chosen function.
        nv: The vocabulary from build_number_vocab.
        sv: The vocabulary from build_string_vocab.
        token_to_id: Token text to token id.
        id_to_token: Token id to token text.

    Returns:
        Each parameter name mapped to its generated value.

    Raises:
        NotImplementedError: If a parameter has an unsupported type.
        ValueError: If a value cannot be generated.
    """
    text = base_text + "{"
    values: Dict[str, Any] = {}

    for i, (name, param) in enumerate(definition.parameters.items()):
        text += ("" if i == 0 else ", ") + json.dumps(name) + ": "

        if param.type == "string":
            text += '"'
        elif param.type not in ("integer", "number", "boolean"):
            raise NotImplementedError(param.type)

        ids = model.encode(text)[0].tolist()

        value: Any
        if param.type in ("integer", "number"):
            raw = generate_number(model, ids, nv, id_to_token,
                                  is_int=(param.type == "integer"))
            value = int(raw) if param.type == "integer" else float(raw)
            text += raw
        elif param.type == "string":
            value = generate_string(model, ids, sv)
            text += json.dumps(value, ensure_ascii=False)[1:]
        else:
            value = generate_boolean(model, ids, token_to_id, id_to_token)
            text += "true" if value else "false"

        values[name] = value

    return values


# Worked examples shown to the model, keyed by function name: they're only
# added when that function exists in the loaded definitions. None of them
# reuse the test prompts, they teach a habit, not an answer.
EXAMPLES: Dict[str, List[Tuple[str, str]]] = {
    "fn_substitute_string_with_regex": [
        (
            "Replace all digits in 'abc123' with '#'",
            '{"source_string": "abc123", "regex": "[0-9]", '
            '"replacement": "#"}',
        ),
        (
            "Replace every space in 'a b c' with underscores",
            '{"source_string": "a b c", "regex": " ", "replacement": "_"}',
        ),
        (
            "Substitute the word 'red' with 'blue' in 'red car'",
            '{"source_string": "red car", "regex": "red", '
            '"replacement": "blue"}',
        ),
    ],
}


def build_prompt(user_prompt: str, functions_defs: List[Definition]) -> str:
    """Build the text the model reads before choosing a function.

    It lists every available function with its parameters and
    description, then the worked examples from EXAMPLES for the functions
    that exist, then the request.

    Args:
        user_prompt: The request to translate.
        functions_defs: The available functions.

    Returns:
        The full prompt, ending with "Function to call:" and a newline.
    """
    lines = [
        "You pick the function that best answers a request.",
        "Available functions:",
    ]

    for d in functions_defs:
        params = ", ".join(f"{n}: {p.type}" for n, p in d.parameters.items())
        lines.append(f"- {d.name}({params}): {d.description}")
    lines.append("")

    # same layout as the real request below, so the model copies the pattern
    for d in functions_defs:
        for request, arguments in EXAMPLES.get(d.name, []):
            lines.append(f"Request: {request}")
            lines.append("Function to call:")
            lines.append(d.name)
            lines.append("Arguments as JSON:")
            lines.append(arguments)
            lines.append("")

    lines.append(f"Request: {user_prompt}")
    lines.append("Function to call:")
    return "\n".join(lines) + "\n"
