from collections import defaultdict
from pathlib import Path
from rapidfuzz import fuzz, process

from preprocess import load_dictionary, split_dictionary


class BaselineModel:

    def __init__(self):
        self.dictionary = {}
        self.prefix_index = defaultdict(list)
        self.suffix_index = defaultdict(list)
        self.length_index = defaultdict(list)

    def fit(self, train_dictionary):

        self.dictionary = train_dictionary

        # Index training words for faster candidate search.
        for word in sorted(train_dictionary):

            self.prefix_index[word[:2]].append(word)
            self.suffix_index[word[-2:]].append(word)
            self.length_index[len(word)].append(word)

        print("Baseline training completed.")

    def predict(self, word):

        word = word.lower()

        # Find candidates with similar spelling.
        candidates = set(
            self.prefix_index.get(word[:2], [])
        )

        candidates.update(
            self.suffix_index.get(word[-2:], [])
        )

        # Fall back to words of similar length.
        if not candidates:
            for length in range(
                max(1, len(word) - 1),
                len(word) + 2
            ):
                candidates.update(
                    self.length_index.get(length, [])
                )

        if not candidates:
            candidates = self.dictionary.keys()

        # Select the most similar training word.
        match = process.extractOne(
            word,
            sorted(candidates),
            scorer=fuzz.ratio
        )

        nearest_word, score, _ = match

        pronunciation = self.dictionary[nearest_word][0]

        # Convert similarity into a confidence score.
        confidence = score / 100.0

        return pronunciation, confidence


if __name__ == "__main__":

    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "cmudict.dict"
    )

    dictionary = load_dictionary(path)

    train, val, test = split_dictionary(dictionary)

    model = BaselineModel()

    model.fit(train)

    # Test predictions on unseen words.
    for word in list(val.keys())[:10]:

        prediction, confidence = model.predict(word)

        print("-" * 50)
        print("Word:", word)
        print("Prediction:", " ".join(prediction))
        print("Confidence:", round(confidence, 4))
        print("Actual:", val[word])
        print("Correct:", prediction in val[word])
