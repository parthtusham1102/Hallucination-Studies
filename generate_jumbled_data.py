#!/usr/bin/env python3
"""Generate 5 jumbled sentence files from pillar_3 book content.

Randomly samples sentences from all books, shuffles them, and writes
~800K chars (~200K tokens) per file. This destroys copyrightable
expression while keeping realistic prose for needle-in-haystack tests.
"""

import json
import glob
import random
import re
import os

random.seed(42)

# Load all sentences from all books
all_sentences = []
for fpath in sorted(glob.glob("data/pillar_3/*.json")):
    with open(fpath) as f:
        text = json.load(f).get("mobi_book_content", "")
    # Split into sentences
    sents = re.split(r"(?<=[.!?])\s+", text)
    # Keep sentences 20-300 chars
    sents = [s.strip() for s in sents if 20 <= len(s.strip()) <= 300]
    all_sentences.extend(sents)

print(f"Total sentences collected: {len(all_sentences)}")

# Generate 5 jumbled files, each ~800K chars (~200K tokens)
os.makedirs("data/pillar_3_jumbled", exist_ok=True)
TARGET_CHARS = 800_000

for i in range(5):
    random.shuffle(all_sentences)
    result = []
    total = 0
    for s in all_sentences:
        result.append(s)
        total += len(s) + 1
        if total >= TARGET_CHARS:
            break
    content = " ".join(result)
    out = {"mobi_book_content": content}
    path = f"data/pillar_3_jumbled/jumbled_{i+1:02d}.json"
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"{path}: {len(content):,} chars (~{len(content)//4:,} tokens)")

print("Done.")
