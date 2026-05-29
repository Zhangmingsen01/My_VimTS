import json
import pickle
from pathlib import Path


DEFAULT_CHARSET = [
    " ", "!", '"', "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".",
    "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<",
    "=", ">", "?", "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W",
    "X", "Y", "Z", "[", "\\", "]", "^", "_", "`", "a", "b", "c", "d",
    "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q",
    "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "}", "~",
]


def _normalize_char_list(chars):
    out = []
    for char in chars:
        if isinstance(char, int):
            out.append(chr(char))
        elif isinstance(char, str):
            if len(char) != 1:
                raise ValueError(f"Character dictionary entries must be single characters: {char!r}")
            out.append(char)
        else:
            raise TypeError(f"Unsupported character dictionary entry type: {type(char)}")
    return out


def load_character_dict(path):
    path = Path(path)
    if path.suffix.lower() in {".pkl", ".pickle"}:
        with path.open("rb") as fp:
            chars = pickle.load(fp)
    else:
        with path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
        chars = data["characters"] if isinstance(data, dict) else data
    return _normalize_char_list(chars)


def save_character_dict(path, chars):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chars = _normalize_char_list(chars)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(chars, fp, ensure_ascii=False, indent=2)


def build_char_to_id(chars):
    return {char: idx for idx, char in enumerate(chars)}


def encode_text(text, char_to_id, null_id, length=25):
    encoded = [char_to_id.get(char, null_id) for char in text[:length]]
    encoded.extend([null_id] * (length - len(encoded)))
    return encoded
