import string


ALPHABET_PARTS = {
    "lower": string.ascii_lowercase,
    "lowercase": string.ascii_lowercase,
    "upper": string.ascii_uppercase,
    "uppercase": string.ascii_uppercase,
    "digits": string.digits,
    "numbers": string.digits,
    "alnum62": string.ascii_lowercase + string.ascii_uppercase + string.digits,
    "alphanumeric": string.ascii_lowercase + string.ascii_uppercase + string.digits,
}


def build_alphabet(spec: str = "upper,digits") -> str:
    if spec is None:
        spec = "upper,digits"
    tokens = [token.strip() for token in str(spec).split(",") if token.strip()]
    if not tokens:
        raise ValueError("alphabet must include at least one token")

    chars = []
    seen = set()
    for token in tokens:
        if token in ALPHABET_PARTS:
            values = ALPHABET_PARTS[token]
        elif token.startswith("chars:"):
            values = token.removeprefix("chars:")
        else:
            raise ValueError(
                f"Unknown alphabet token {token!r}; choices are "
                f"{tuple(sorted(ALPHABET_PARTS))} or chars:<literal>"
            )
        for char in values:
            if char not in seen:
                seen.add(char)
                chars.append(char)

    if not chars:
        raise ValueError("alphabet resolved to no characters")
    return "".join(chars)
