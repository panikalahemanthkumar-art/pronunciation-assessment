import math
from collections import defaultdict, Counter
from pathlib import Path

from preprocess import load_dictionary, split_dictionary


class PronunciationModel:

    def __init__(self):

        self.context_counts = defaultdict(Counter)
        self.letter_counts = defaultdict(Counter)

        # Initial phonetic knowledge used for alignment.
        self.phone_map = {
            "a": "AE AH AA AO EY",
            "b": "B",
            "c": "K S CH",
            "d": "D JH",
            "e": "EH IY ER AH",
            "f": "F",
            "g": "G JH",
            "h": "HH",
            "i": "IH IY AY",
            "j": "JH",
            "k": "K",
            "l": "L",
            "m": "M",
            "n": "N NG",
            "o": "AA AO OW AH UH",
            "p": "P F",
            "q": "K",
            "r": "R ER",
            "s": "S Z SH ZH",
            "t": "T TH CH",
            "u": "AH UW UH Y",
            "v": "V",
            "w": "W",
            "x": "K S Z",
            "y": "Y IY IH AY",
            "z": "Z S"
        }

        self.phone_map = {
            letter: set(phones.split())
            for letter, phones in self.phone_map.items()
        }

    def alignment_cost(self, letter, phones):

        if not phones:
            return 0.8

        allowed = self.phone_map.get(letter, set())

        cost = sum(
            0.1 if phone in allowed else 1.4
            for phone in phones
        )

        return cost + 0.35 * (len(phones) - 1)

    def align(self, word, phones):

        n, m = len(word), len(phones)

        dp = [
            [float("inf")] * (m + 1)
            for _ in range(n + 1)
        ]

        back = [
            [None] * (m + 1)
            for _ in range(n + 1)
        ]

        dp[0][0] = 0.0

        max_phones = max(3, math.ceil(m / n))

        # Monotonic grapheme-to-phoneme alignment.
        for i in range(n):

            for j in range(m + 1):

                if math.isinf(dp[i][j]):
                    continue

                for k in range(
                    min(max_phones, m - j) + 1
                ):

                    segment = tuple(phones[j:j + k])

                    cost = (
                        dp[i][j]
                        + self.alignment_cost(
                            word[i], segment
                        )
                    )

                    if cost < dp[i + 1][j + k]:

                        dp[i + 1][j + k] = cost
                        back[i + 1][j + k] = j

        aligned = []
        j = m

        for i in range(n, 0, -1):

            previous = back[i][j]

            if previous is None:
                return []

            aligned.append(
                tuple(phones[previous:j])
            )

            j = previous

        return aligned[::-1]

    def context(self, word, index):

        padded = "^^" + word + "$$"

        return padded[index:index + 5]

    def fit(self, train_dictionary):

        print("Training pronunciation model...")

        for number, (word, variants) in enumerate(
            train_dictionary.items(), 1
        ):

            # Learn from each valid pronunciation.
            for phones in variants:

                alignment = self.align(word, phones)

                if len(alignment) != len(word):
                    continue

                for i, segment in enumerate(alignment):

                    letter = word[i]
                    context = self.context(word, i)

                    self.context_counts[
                        context
                    ][segment] += 1

                    self.context_counts[
                        context[1:4]
                    ][segment] += 1

                    self.letter_counts[
                        letter
                    ][segment] += 1

            if number % 10000 == 0:

                print(
                    f"Processed {number} training words"
                )

        print("Main model training completed.")

    def predict(self, word):

        word = word.lower()

        prediction = []
        probabilities = []

        for i, letter in enumerate(word):

            context = self.context(word, i)

            counts = self.context_counts.get(context)

            penalty = 1.0

            # Back off to a shorter character context.
            if not counts or sum(counts.values()) < 5:

                counts = self.context_counts.get(
                    context[1:4]
                )

                penalty = 0.9

            # Fall back to individual letter mappings.
            if not counts:

                counts = self.letter_counts.get(letter)

                penalty = 0.7

            if not counts:

                probabilities.append(0.01)
                continue

            segment, frequency = counts.most_common(1)[0]

            total = sum(counts.values())

            probability = (
                frequency / (total + 2)
            ) * penalty

            prediction.extend(segment)

            probabilities.append(
                max(probability, 1e-10)
            )

        # Length-normalized sequence confidence.
        if probabilities and prediction:

            confidence = math.exp(
                sum(math.log(p) for p in probabilities)
                / len(probabilities)
            )

        else:
            confidence = 0.0

        return tuple(prediction), confidence


if __name__ == "__main__":

    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "cmudict.dict"
    )

    dictionary = load_dictionary(path)

    train, val, test = split_dictionary(dictionary)

    model = PronunciationModel()

    model.fit(train)

    print("\nValidation examples:\n")

    for word in list(val.keys())[:10]:

        prediction, confidence = model.predict(word)

        print("-" * 50)
        print("Word:", word)
        print("Prediction:", " ".join(prediction))
        print("Confidence:", round(confidence, 4))
        print("Actual:", val[word])
        print("Correct:", prediction in val[word])
