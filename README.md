# Recipes OCR

A command-line tool for digitizing and extracting recipes from images using computer vision and AI.

This project uses [OpenCV](https://pypi.org/project/opencv-python/) for image 
preprocessing (cleaning, thresholding) and [OpenAI](https://platform.openai.com/docs/overview) 
to parse the visual data into structured recipe formats.

```bash
uv run ./run_ocr.sh <path_to_directory_with_images> <path_to_output_directory>
```

### Input:

![Sample Recipe Image - Cranberry Pumpkin Bread](./img/PXL_20250901_004315028-0-0.jpg)

### Output:

```text
Cranberry Pumpkin Bread

1 cup canned or cooked pumpkin
1 cup sugar
1/2 cup milk
2 eggs
1/4 cup butter or margarine, melted
2 cups all-purpose flour
2 teaspoons baking powder
1 teaspoon ground cinnamon
1/2 teaspoon baking soda
1/2 teaspoon ground nutmeg
1/2 teaspoon ground ginger
1 cup chopped walnuts
1 cup fresh or frozen cranberries

In a mixing bowl, beat pumpkin, sugar, milk, eggs and butter. Combine dry ingredients; stir into
pumpkin mixture. Fold in walnuts and cranberries. Pour into a greased 9-in. x 5-in. x 3-in. loaf
pan. Bake at 350° for 70 minutes or until a toothpick inserted in the center comes out clean. Cool
in pan for 10 minutes; remove to a wire rack to cool completely. Yield: 1 loaf.
```
-----

## Features

*   **Image Preprocessing**: Image cleanup pipeline (grayscale, noise removal, 
    adaptive thresholding) to prepare recipe photos for OCR/extraction.
*   **AI Powered**: Leverages OpenAI's models to interpret text and structure 
    ingredients and recipe steps.
*   **CLI Interface**: Built with [`click`](https://click.palletsprojects.com/en/stable/) 
    and [`rich`](https://rich.readthedocs.io/en/stable/).

## Requirements

*   Python 3.13+
*   [uv](https://github.com/astral-sh/uv) for dependency management.
*   OpenAI API key.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd recipes-ocr
    ```

2.  **Install dependencies:**
    This project uses `uv` to manage dependencies.
    ```bash
    uv sync
    ```

3.  **Environment Setup:**
    This project assumes you have an OpenAI API key available in an environment variable named 
    `OPENAI_API_KEY`. If you don't have one, you can get one [here](https://platform.openai.com/api-keys).
    ```bash
    export OPENAI_API_KEY=your_api_key_here
    ```

## Usage

The project installs a command-line tool named `recipes`. You can run it via `uv run`:
```bash
uv run recipes --help
```
Or, assuming you have run `uv sync` or otherwise created a virtual environment in 
`recipes-ocr/.venv` with the dependencies installed, you can activate the environment 
and run the tool directly:
```bash
source .venv/bin/activate
recipes --help
```

### Convenience Script

A shell script is provided for quick execution of all steps in the pipeline:
```bash
# make the script executable if it isn't already:
# chmod +x run_ocr.sh
./run_ocr.sh <path_to_directory_with_images> <path_to_output_directory>
```
This script preprocesses all images in the input directory, runs OCR on each image, 
waits for the results to be available, and writes the extracted text to files in the 
output directory (one text file per image). Read on for more details on each step, 
as well as how to run them individually if you wish.

### Preprocessing
OCR performs much better on clean black-and-white scans than on color photos. The 
preprocessing step cleans up photos by converting them to grayscale, removing noise, and 
applying adaptive thresholding.

This preprocessing runs entirely locally using OpenCV. It does not use the OpenAI API.

```bash
recipes preprocess <path_to_directory_with_images> <path_to_output_directory>
```
Here is the result of preprocessing the sample image above:
![Sample Preprocessed Image](./img/PXL_20250901_004315028-0-0-preprocessed.jpg)

### On-demand OCR

Run a single image through the AI-powered OCR and print the result to the console. 
**This will incur a small cost. To run larger batches of images instead of a single 
image, use the batch process below rather than running this command many times over.
It will be substantially cheaper.**

```bash
recipes ocr extract-text <path_to_image>
```

### Batch OCR - Prepare batch file

Prepare a [batch file](https://platform.openai.com/docs/guides/batch#1-prepare-your-batch-file)
containing prompts and image data for OpenAI's Batch API. The image directory should 
be the one containing the preprocessed images from the preprocessing step above, and 
the output file should be a [JSON Lines file](https://jsonlines.org/). The output 
file doesn't necessarily need to exist beforehand; if it does, it will be overwritten.
```bash
recipes ocr batch-prepare <path_to_directory_with_images> <path_to_output_file>
```

### Batch OCR - Submit batch job

Submit a batch job to the OpenAI API using the batch file prepared in the previous 
step, and write the batch ID to the output file. The batch ID is important for tracking 
the status of the job and retrieving the results. It will also be printed to the 
console.
```bash
recipes ocr batch-submit <path_to_batch_file> <batch_id_file>
```

### Batch OCR - Retrieve results
[Retrieve](https://platform.openai.com/docs/guides/batch#5-retrieve-the-results) and 
parse the results of the batch job once it is completed. The results will be written to 
the output file, which should be another JSON Lines file.

```bash
recipes ocr batch-retrieve <batch_id_file> <path_to_output_file>
```
This command pings the API for the current status of the job every ten seconds until 
it is either completed or failed. Progress is printed to the console. You can use 
CTRL+C to stop this command at any time and it will not stop the job from running. 
Just run it again later to retrieve the results.

### Batch OCR - Post-processing
The batch results come in a single JSON Lines file, along with other API respones 
metadata. This final step parses out just the recipe text and writes it to files 
whose names match the names of the input images.

```bash
recipes ocr batch-postprocess <path_to_batch_results_file> <path_to_output_directory>
```

## API Usage
This project takes advantage of the [OpenAI Batch API](https://platform.openai.com/docs/guides/batch) 
to conserve costs. Processing a batch of 200 images using GPT-5 costs me about $1.50.
