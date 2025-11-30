import json
from pathlib import Path
from time import sleep

import click
from rich.console import Console
from rich.progress import track

from recipes import ai, image
from recipes.utils import VALID_FILETYPES

console = Console()


@click.group("recipes-ocr")
def main():
    pass


@main.command()
@click.argument("src", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument(
    "dst",
    type=click.Path(file_okay=False, writable=True, resolve_path=True, path_type=Path),
)
def preprocess(src, dst):
    """Preprocess images in SRC and write them to DST."""
    click.echo(f"Reading images from {src}")
    click.echo(f"Writing images to {dst}")
    valid_files = [f for f in src.iterdir() if f.suffix in VALID_FILETYPES]
    if len(valid_files) == 0:
        raise click.UsageError("No valid files found in SRC")

    dst.mkdir(parents=True, exist_ok=True)
    for fp in track(valid_files, description="Preprocessing images..."):
        image.preprocess(fp, dst)


@main.group()
def ocr():
    """Commands for interacting with the OCR AI."""


@ocr.command()
@click.argument("src", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--model", type=str, default="gpt-5", show_default=True, help="The OpenAI model to use."
)
def extract_text(src: Path, model: str):
    """Extract text from SRC using the specified OpenAI model."""
    result = ai.extract_text(src, model)
    click.echo(result)


@ocr.command()
@click.argument("src", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("dst", type=click.File("w"))
@click.option(
    "--model", type=str, default="gpt-5", show_default=True, help="The OpenAI model to use."
)
def batch_prepare(src, dst, model):
    """Create an OpenAI batch file from images in SRC and write it to DST."""
    click.echo("Preparing batch file...")
    tasks = ai.assemble_batch_tasks(src.iterdir(), model)
    for task in tasks:
        dst.write(json.dumps(task) + "\n")


@ocr.command()
@click.argument("src", type=click.File("rb"))
@click.argument("dst", type=click.File("w"))
def batch_submit(src, dst):
    """Start a batch job on the OpenAI API from the batch file SRC and write the job ID to DST."""
    click.echo("Submitting batch job...")
    batch_job_id = ai.create_batch_job(src)
    dst.write(batch_job_id)
    click.echo(f"Batch job ID: {batch_job_id}")


@ocr.command()
@click.argument("src", type=click.File("r"))
@click.argument(
    "dst", type=click.Path(file_okay=False, writable=True, resolve_path=True, path_type=Path)
)
def batch_retrieve(src, dst):
    """Check the status of the batch job with ID from SRC and write the results to DST."""
    batch_job_id = src.read()
    batch_job_status = None
    with console.status("[bold green]Checking batch job status...") as status:
        while batch_job_status not in ("completed", "failed"):
            sleep(10)
            batch_job_status, tasks_total, tasks_complete = ai.check_batch_job_status_and_retrieve(
                batch_job_id, dst
            )
            status.update(
                f"[bold green]Batch job status: {batch_job_status} ({tasks_complete}/{tasks_total})"
            )

    if batch_job_status == "failed":
        raise click.ClickException("Batch job failed.")

    click.echo(f"Batch job completed successfully. Results written to {dst}.")


@ocr.command()
@click.argument("src", type=click.File("r"))
@click.argument(
    "dst", type=click.Path(file_okay=False, writable=True, resolve_path=True, path_type=Path)
)
def batch_postprocess(src, dst):
    """Postprocess the results from SRC and write them to the folder DST."""
    click.echo(f"Writing text files to {dst}")

    dst.mkdir(parents=True, exist_ok=True)
    for line in track(src.readlines(), description="Postprocessing text..."):
        ai.process_batch_job_result(json.loads(line), dst)
