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
    """Assemble the body of a prompt for the OpenAI API.

    Args:
        img: The image as a base64-encoded string.
        model: The OpenAI model to use for text extraction.

    Returns:
        The prompt body, including system and user prompts.
    """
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
    """Assemble a batch task for the OpenAI API.

    Args:
        img: The image as a base64-encoded string.
        model: The OpenAI model to use for text extraction.
        custom_id: A custom identifier for the batch task. Should be unique within the batch.

    Returns:
        The assembled batch task.
    """
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": assemble_prompt_body(img, model),
    }


def assemble_batch_tasks(files: Iterable[Path], model: str) -> list[dict[str, Any]]:
    """Assemble multiple batch tasks for the OpenAI API.

    Args:
        files: An iterable of file paths to process. Files not ending with (.jpg, .jpeg, .png)
            will be skipped.
        model: The OpenAI model to use for text extraction.

    Returns:
        A list of batch tasks.
    """
    return [
        assemble_batch_task(utils.encode_image(fp), model, custom_id=fp.stem)
        for fp in files
        if fp.suffix in utils.VALID_FILETYPES
    ]


def create_batch_job(file: bytes) -> str:
    """Submit a batch job via the OpenAI API.

    Args:
        file: The batch file content, as bytes.

    Returns:
        The ID of the created batch job.
    """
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
    """Check the status of a batch job and retrieve results if completed.

    The status of the batch job is retrieved from the OpenAI API. If the job is complete, the
    results are written to `dst`. If it is not complete, nothing happens. In either case, the
    job status, total number of requests, and number of completed requests are returned as a
    tuple for progress tracking.

    Args:
        batch_job_id: The ID of the batch job to check.
        dst: The destination path to save the results.

    Returns:
        A tuple containing the batch job status, total requests, and completed requests.
    """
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
    """Extract text from an image using the specified OpenAI model.

    Args:
        fp: The path to the image file.
        model: The OpenAI model to use for text extraction.

    Returns:
        The extracted text from the image.
    """
    img = utils.encode_image(fp)
    response = client.responses.create(**assemble_prompt_body(img, model))
    return utils.rewrap(response.output_text, 100)


def process_batch_job_result(result: dict[str, Any], dst: Path) -> None:
    """Process the result of a batch job and save the extracted text to a file.

    Args:
        result: A dictionary containing the batch job result. This should be a single line of the
            batch result file from the OpenAI API, parsed from JSON to a dictionary with
            `json.loads()`.
        dst: The destination path to save the extracted text.
    """
    file = Path(result["custom_id"]).with_suffix(".txt")
    output_list = result["response"]["body"]["output"]
    # text is contained in the output element where type == "message"
    output_text = next(dropwhile(lambda x: x["type"] != "message", output_list), None)
    if output_text is not None:
        content = output_text["content"][0]["text"]
        dst.mkdir(exist_ok=True, parents=True)
        (dst / file).write_text(utils.rewrap(content, 100))
