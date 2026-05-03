#!/usr/bin/env python3
"""Generate 5 synthetic technical prose files for Pillar 3 context.

Uses Claude to generate ~200K tokens of original technical content per file
across varied domains. No copyrighted material.
"""

import json
import logging
import os
import sys

import boto3

os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s — %(message)s")
logger = logging.getLogger("gen_synthetic")

REGION = "us-east-1"
MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"  # Fast + cheap for bulk generation
OUT_DIR = "data/pillar_3_synthetic"
NUM_FILES = 5
# Each file needs ~800K chars. We'll generate in chunks of ~30K chars each.
CHUNKS_PER_FILE = 28
TARGET_CHARS_PER_CHUNK = 30_000

TOPICS = [
    [
        "industrial water treatment plant operations and maintenance procedures",
        "geothermal energy extraction techniques in volcanic regions",
        "railway signaling systems and interlocking logic design",
        "agricultural soil chemistry and nutrient cycling processes",
        "satellite orbit determination and station-keeping maneuvers",
    ],
    [
        "deep sea mining equipment specifications and safety protocols",
        "urban stormwater management and green infrastructure design",
        "high-voltage power transmission line engineering standards",
        "food preservation techniques in commercial processing facilities",
        "aircraft structural fatigue analysis and inspection schedules",
    ],
    [
        "cement manufacturing process optimization and quality control",
        "fiber optic cable installation in submarine environments",
        "warehouse automation systems and conveyor belt engineering",
        "municipal solid waste incineration plant operations",
        "bridge foundation design in seismically active zones",
    ],
    [
        "pharmaceutical tablet coating processes and equipment calibration",
        "wind turbine blade manufacturing using composite materials",
        "underground mine ventilation system design and monitoring",
        "commercial greenhouse climate control automation",
        "port container terminal logistics and crane operations",
    ],
    [
        "paper pulp processing and bleaching chemical management",
        "natural gas pipeline integrity management programs",
        "textile dyeing wastewater treatment and recycling systems",
        "elevator and escalator maintenance engineering standards",
        "dam safety monitoring instrumentation and data analysis",
    ],
]

PROMPT_TEMPLATE = """\
Write a detailed technical document section about {topic}. \
Include specific numerical values, measurements, equipment model numbers, \
procedural steps, safety thresholds, and technical specifications. \
Use a formal engineering report style with subsections. \
Write approximately {target_words} words of dense technical content. \
Do NOT include any copyrighted material. Generate entirely original content. \
Output only the technical prose, no markdown formatting or headers."""


def generate_chunk(client, topic: str, target_words: int = 800) -> str:
    prompt = PROMPT_TEMPLATE.format(topic=topic, target_words=target_words)
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 0.9,
    })
    response = client.invoke_model(
        modelId=MODEL,
        contentType="application/json",
        accept="application/json",
        body=body,
    )
    resp_body = json.loads(response["body"].read())
    text_parts = [
        b["text"] for b in resp_body.get("content", [])
        if b.get("type") == "text"
    ]
    return "\n".join(text_parts)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    session = boto3.Session(profile_name="your-profile-name")  # use your own
    client = session.client("bedrock-runtime", region_name=REGION)

    for file_idx in range(NUM_FILES):
        logger.info("=== Generating file %d/%d ===", file_idx + 1, NUM_FILES)
        topics = TOPICS[file_idx]
        all_text = []
        total_chars = 0

        chunk_num = 0
        while total_chars < 800_000:
            topic = topics[chunk_num % len(topics)]
            logger.info(
                "  Chunk %d (topic: %s...) — %d/%d chars so far",
                chunk_num + 1, topic[:40], total_chars, 800_000,
            )
            try:
                chunk = generate_chunk(client, topic)
                all_text.append(chunk)
                total_chars += len(chunk)
            except Exception as exc:
                logger.error("  Failed: %s — retrying", exc)
                continue
            chunk_num += 1

        content = "\n\n".join(all_text)
        out_path = os.path.join(OUT_DIR, f"synthetic_{file_idx + 1:02d}.json")
        with open(out_path, "w") as f:
            json.dump({"mobi_book_content": content}, f)
        logger.info(
            "  Written %s: %d chars (~%d tokens)",
            out_path, len(content), len(content) // 4,
        )

    logger.info("Done. %d files in %s", NUM_FILES, OUT_DIR)


if __name__ == "__main__":
    main()
