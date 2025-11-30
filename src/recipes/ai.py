from collections.abc import Iterable
from itertools import dropwhile
from pathlib import Path
from typing import Any

from openai import OpenAI

from recipes import utils

client = OpenAI()

_SYSTEM_PROMPT = """\
You will be given an image containing text. Your goal is to transcribe the text. The text is all or
part of a recipe. It is likely printed text from a magazine or web page, but it could be 
handwritten. It likely contains a recipe title, ingredient list, and directions. The ingredient 
list is likely to be bulleted and may contain typeset fractional quantities. Make sure to include 
the ingredient quantities and units of measure in the output.

Respond with the transcribed text."""


def assemble_prompt_body(img: str, model: str) -> dict[str, Any]:
    return {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": _SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{img}",
                    },
                ],
            },
        ],
    }


def assemble_batch_task(img: str, model: str, *, custom_id: str) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": assemble_prompt_body(img, model),
    }


def assemble_batch_tasks(files: Iterable[Path], model: str) -> list[dict[str, Any]]:
    return [
        assemble_batch_task(utils.encode_image(fp), model, custom_id=fp.stem)
        for fp in files
        if fp.suffix in utils.VALID_FILETYPES
    ]


def create_batch_job(file: bytes) -> str:
    batch_file = client.files.create(file=file, purpose="batch")
    batch_job = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/responses",
        completion_window="24h",
    )
    return batch_job.id


def check_batch_job_status_and_retrieve(
    batch_job_id: str, dst: Path
) -> tuple[str, int | None, int | None]:
    batch_job = client.batches.retrieve(batch_job_id)
    if batch_job.status == "completed" and batch_job.output_file_id is not None:
        results = client.files.content(batch_job.output_file_id).content
        dst.write_bytes(results)

    requests_total = None
    requests_completed = None
    if batch_job.request_counts is not None:
        requests_total = batch_job.request_counts.total
        requests_completed = batch_job.request_counts.completed

    return batch_job.status, requests_total, requests_completed


def extract_text(fp: Path, model: str) -> str:
    img = utils.encode_image(fp)
    response = client.responses.create(**assemble_prompt_body(img, model))
    return utils.rewrap(response.output_text, 100)


def process_batch_job_result(result: dict[str, Any], dst: Path) -> None:
    file = Path(result["custom_id"]).with_suffix(".txt")
    output_list = result["response"]["body"]["output"]
    output_text = next(dropwhile(lambda x: x["type"] != "message", output_list), None)
    if output_text is not None:
        content = output_text["content"][0]["text"]
        dst.mkdir(exist_ok=True, parents=True)
        (dst / file).write_text(utils.rewrap(content, 100))
