import json
import re
from typing import Any, Dict, List, Optional, Set

from .models import Definition  # adjust to the module that defines Definition


def answer_checking(model: Any, full_prompt: str,
                    id_to_token: Dict[int, str],
                    token_to_id: Dict[str, int],
                    predefined_functions: List[str]) -> Optional[str]:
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
            print("error")
            return None
        index = max(allowed_tokens, key=lambda token_id: values[token_id])
        answer = answer + id_to_token[index]
        input_ids.append(index)

    return answer if answer in predefined_functions else None


def build_number_vocab(token_to_id: Dict[str, int]) -> Dict[str, Any]:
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


def build_string_vocab(token_to_id: Dict[str, int]) -> Dict[str, Set[int]]:
    content: Set[int] = set()
    closers: Set[int] = set()
    for tok, tid in token_to_id.items():
        text = tok.replace("Ġ", " ")
        if not text:
            continue
        if text[0] == '"':
            closers.add(tid)          # tokens that start a closing quote
        elif '"' in text or "\\" in text or any(c in text for c in "Ċĉč"):
            continue                  # would break the JSON string
        else:
            content.add(tid)
    return {"content": content, "closers": closers}


def generate_string(model: Any, input_ids: List[int],
                    sv: Dict[str, Set[int]], max_len: int = 40) -> str:
    chosen: List[int] = []
    for _ in range(max_len):
        logits = model.get_logits_from_input_ids(input_ids)
        best_content = max(sv["content"], key=lambda t: logits[t])
        best_close = max(sv["closers"], key=lambda t: logits[t])

        if logits[best_close] > logits[best_content]:
            break                     # the model wants to end the string

        chosen.append(best_content)
        input_ids.append(best_content)

    return str(model.decode(chosen)) if chosen else ""


def generate_boolean(model: Any, input_ids: List[int],
                     token_to_id: Dict[str, int],
                     id_to_token: Dict[int, str]) -> bool:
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


def build_prompt(user_prompt: str, functions_defs: List[Definition]) -> str:
    lines = [
        "You pick the function that best answers a request.",
        "Available functions:",
    ]

    for d in functions_defs:
        params = ", ".join(f"{n}: {p.type}" for n, p in d.parameters.items())
        lines.append(f"- {d.name}({params}): {d.description}")
    lines.append("")
    lines.append(f"Request: {user_prompt}")
    lines.append("Function to call:")
    return "\n".join(lines) + "\n"
