import re
import random
from pathlib import Path


def load_dictionary(path, keep_stress=False):
    dictionary = {}

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            # Remove trailing comments.
            line = line.split("#", 1)[0].strip()

            if not line or line.startswith(";;;"):
                continue

            parts = line.split()

            if len(parts) < 2:
                continue

            # Group alternate pronunciations under one word.
            word = re.sub(r"\(\d+\)$", "", parts[0]).lower()

            phones = parts[1:]

            # Remove vowel stress digits.
            if not keep_stress:
                phones = [
                    re.sub(r"[012]$", "", phone)
                    for phone in phones
                ]

            pronunciation = tuple(phones)

            dictionary.setdefault(word, [])

            if pronunciation not in dictionary[word]:
                dictionary[word].append(pronunciation)

    return dictionary


def split_dictionary(dictionary, seed=42):
    words = sorted(dictionary.keys())

    rng = random.Random(seed)
    rng.shuffle(words)

    n = len(words)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train = {w: dictionary[w] for w in words[:train_end]}
    val = {w: dictionary[w] for w in words[train_end:val_end]}
    test = {w: dictionary[w] for w in words[val_end:]}

    # Verify that no word appears in multiple splits.
    assert not (set(train) & set(val))
    assert not (set(train) & set(test))
    assert not (set(val) & set(test))

    return train, val, test


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "cmudict.dict"

    dictionary = load_dictionary(path)
    train, val, test = split_dictionary(dictionary)

    print("Dataset loaded successfully")
    print("Unique words:", len(dictionary))
    print("Training words:", len(train))
    print("Validation words:", len(val))
    print("Testing words:", len(test))

    print("Multiple pronunciations:", sum(
        len(p) > 1 for p in dictionary.values()
    ))

    print("Example - read:", dictionary.get("read"))
    print("Data leakage check: PASSED")
