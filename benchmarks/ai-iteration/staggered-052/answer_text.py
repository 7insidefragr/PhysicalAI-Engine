import re

def final_assessment(decoded):
    # Keep the delimiters during decoding so a tokenizer cannot silently remove them.
    if "</think>" in decoded:
        decoded = decoded.rsplit("</think>", 1)[1]
    decoded = decoded.split("<think>", 1)[0]
    decoded = re.sub(r"<\|[^|]*\|>|</?answer>", "", decoded).strip()
    if not decoded:
        raise ValueError("The model produced no final assessment")
    return decoded


