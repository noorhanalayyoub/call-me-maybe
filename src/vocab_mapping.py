"""Mapping between token texts and token ids."""

import json
from typing import Any


def vocab_mapping(model: Any) -> tuple[dict[str, int], dict[int, str]]:
    """Read the model's vocabulary file and map it in both directions.

    Args:
        model: The loaded Small_LLM_Model.

    Returns:
        A pair (token_to_id, id_to_token). Token texts are written the
        tokenizer's way: a leading space is "Ġ", a newline is "Ċ".

    Raises:
        OSError: If the vocabulary file cannot be opened.
        ValueError: If the vocabulary file is not valid JSON.
    """
    path = model.get_path_to_vocab_file()
    with open(path, "r", encoding="utf-8") as fd:
        token_to_id: dict[str, int] = json.load(fd)

    id_to_token = {token_id: token for token, token_id in token_to_id.items()}
    return token_to_id, id_to_token
