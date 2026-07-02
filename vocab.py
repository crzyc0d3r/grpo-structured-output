"""Token vocabulary for the toy structured-output policy.

The policy composes an "LLM answer" for an invoice-extraction prompt out
of coarse tokens. Placeholder tokens (<vendor>, <amount:number>, ...) are
filled from the invoice record at render time, so the policy only has to
learn *structure* — which is exactly the thing reward training fixes.

The vocabulary deliberately contains the classic failure modes of
prompted models asked for JSON:
  * <note>            — a line of prose in front of the object (parse error)
  * <amount:string>   — the amount typed as a string (schema violation)
  * <currency:word>   — a currency spelled out instead of an ISO code
                        (fails the enum check)
"""

END = "<end>"

TOKENS = [
    END,             # 0 — stop generating
    "{",             # 1
    "}",             # 2
    ",",             # 3
    '"vendor":',     # 4
    '"date":',       # 5
    '"amount":',     # 6
    '"currency":',   # 7
    "<vendor>",      # 8  -> "Acme Corp"        (valid string)
    "<date>",        # 9  -> "2026-03-14"       (valid string)
    "<amount:number>",   # 10 -> 142.5          (valid number)
    "<amount:string>",   # 11 -> "142.5"        (WRONG: number as string)
    "<currency>",        # 12 -> "USD"          (valid enum member)
    "<currency:word>",   # 13 -> "US dollars"   (WRONG: fails enum)
    "<note>",            # 14 -> leading prose  (WRONG: breaks the parser)
]

TOKEN_TO_ID = {tok: i for i, tok in enumerate(TOKENS)}
VOCAB_SIZE = len(TOKENS)
MAX_LEN = 16

# The one token sequence that renders to schema-perfect JSON.
IDEAL_SEQUENCE = [
    "{",
    '"vendor":', "<vendor>", ",",
    '"date":', "<date>", ",",
    '"amount":', "<amount:number>", ",",
    '"currency":', "<currency>",
    "}",
    END,
]


def detokenize(token_ids, record):
    """Render a token-id sequence into the text an LLM would emit."""
    substitutions = {
        "<vendor>": '"%s"' % record["vendor"],
        "<date>": '"%s"' % record["date"],
        "<amount:number>": repr(record["amount"]),
        "<amount:string>": '"%s"' % record["amount"],
        "<currency>": '"%s"' % record["currency"],
        "<currency:word>": '"%s"' % record["currency_word"],
        "<note>": "Sure! Here is the JSON you asked for: ",
    }
    parts = []
    for tid in token_ids:
        tok = TOKENS[tid]
        if tok == END:
            break
        parts.append(substitutions.get(tok, tok))
    return " ".join(parts)
