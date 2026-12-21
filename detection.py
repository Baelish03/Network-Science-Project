"""Language detection for short, noisy social media text (e.g. comments)."""

import re
import torch
from transformers import pipeline
#from transformers.utils import logging
import emoji

class Detection:
    """
    Detect the language of a text with a Hugging Face text-classification model.

    Attributes:
        num (int): Counter for unexpected/mislabeled languages. Only used by
            the commented-out fallback logic in `detect_language`.
        device (str): "cuda" if a GPU is available, otherwise "cpu".
            Note: it is not currently passed to the pipeline.
        pipe (transformers.Pipeline): Text-classification pipeline whose
            labels are language codes.
    """
    def __init__(self, model_ckpt: str) -> None:
        """
        Load the classification model.

        Args:
            model_ckpt (str): Hugging Face model ID or local checkpoint path of
                a language identification model. The format of the returned
                labels (e.g. "en", "it") depends on this model.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        #logging.disable_progress_bar()
        self.pipe = pipeline("text-classification", model=model_ckpt)

    def clean(self, text: str) -> str:
        """
        Remove noise that could mislead the language classifier.

        Args:
            text (str): Raw input text.

        Returns:
            str: Text without emojis, URLs, mentions and hashtags, with long
                character repetitions shortened and whitespace normalized.
                It can be an empty string.
        """
        # Replace each emoji with a space, so adjacent words don't merge
        text = emoji.replace_emoji(text, replace=' ')
        # Remove URLs, @mentions and #hashtags
        text = re.sub(r'https?://\S+|[@#]\w+', ' ', text)
        # Cap 3+ repeated word characters at 2: "tropppp" -> "tropp"
        text = re.sub(r'(\w)\1{2,}', r'\1\1', text)
        # Collapse multiple spaces/newlines and strip both ends
        return " ".join(text.split())

    def detect_language(self, text: str) -> str:
        """
        Predict the language of a single text.

        Args:
            text (str): Raw input text (cleaned internally).

        Returns:
            Optional[str]: The model's top label (language code); "en" if no
                letters remain after cleaning; None if inference fails.
        """
        cleaned = self.clean(text)
        if not any(c.isalpha() for c in cleaned):
            return "en" # Only emojis, punctuation or digits: nothing to classify, default to "en"
        try:
            # Returns [{"label": str, "score": float}]
            # truncation=True cuts inputs longer than the model's maximum length
            scores = self.pipe(cleaned, top_k=1, truncation=True)
            lang = scores[0]["label"]
        except Exception:
            print("sentence ", cleaned) # Print the problematic text for debugging
            return None

        # old debugging stuff
        #if lang not in ["en", "it", "fr", "es", "pt", "de"]:
            #print("lang ", lang, "\tscores ", scores,
            #"\t text ", text, "\t repr(cleaned) ", repr(cleaned))
            #self.num += 1
            # in the test there are 42 over 1000 comments with weird languages or mislabeled
            #lang = "fr" # fallback
        return lang
