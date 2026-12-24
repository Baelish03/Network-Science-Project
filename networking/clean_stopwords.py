import spacy

class CleanStopwords:
    def __init__(self):
        self.nlp = spacy.blank("en")
        self.stop = self.nlp.Defaults.stop_words - {"i", "we"}

    def clean_many(self, texts, n_process=4, batch_size=1000):
        docs = self.nlp.pipe(
            (t.lower() for t in texts),
            n_process=n_process,
            batch_size=batch_size,
        )
        return [
            " ".join(t.text for t in doc
                     if not (t.text in self.stop or t.is_punct or t.is_space))
            for doc in docs
        ]
