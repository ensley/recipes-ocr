import base64
import textwrap
from pathlib import Path

VALID_FILETYPES = (".jpg", ".jpeg", ".png")


def rewrap(text: str, width: int) -> str:
    lines = text.splitlines()
    return "\n".join(textwrap.fill(line, width=width) for line in lines)


def encode_image(fp: Path) -> bytes:
    return base64.b64encode(fp.read_bytes()).decode("utf-8")
