#!/usr/bin/env bash

IMAGE_DIR="$1"
OUTPUT_DIR="$2"

if [[ -f /tmp/recipes_batch.jsonl ]]; then
  rm /tmp/recipes_batch.jsonl
fi
rm -rf /tmp/preprocessed
mkdir /tmp/preprocessed

recipes preprocess "$IMAGE_DIR" /tmp/preprocessed
recipes ocr batch-prepare /tmp/preprocessed /tmp/recipes_batch.jsonl --model="gpt-5"
recipes ocr batch-submit /tmp/recipes_batch.jsonl "$OUTPUT_DIR"/batch_id.txt
recipes ocr batch-retrieve "$OUTPUT_DIR"/batch_id.txt "$OUTPUT_DIR"/recipes_batch_results.jsonl
recipes ocr batch-postprocess "$OUTPUT_DIR"/recipes_batch_results.jsonl "$OUTPUT_DIR"/results
