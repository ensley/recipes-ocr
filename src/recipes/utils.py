import base64
import textwrap
from pathlib import Path

VALID_FILETYPES = (".jpg", ".jpeg", ".png")


def rewrap(text: str, width: int) -> str:
    """Wrap text to a specified width."""
    lines = text.splitlines()
    return "\n".join(textwrap.fill(line, width=width) for line in lines)


def encode_image(fp: Path) -> str:
    """Encode an image as a base64 string."""
    return base64.b64encode(fp.read_bytes()).decode("utf-8")
