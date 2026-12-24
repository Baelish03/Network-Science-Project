"""Language detection for short, noisy social media text (e.g. comments)."""

import re
from transformers import pipeline
#from transformers.utils import logging
import emoji
from tqdm.auto import tqdm


class Detection:
    """
    Detect the language of a text with a Hugging Face text-classification model.

    Attributes:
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

    def detect_language(self, texts: list[str], batch_size=4) -> list[str]:
        """
        Detect the language of a batch of raw texts.

        Args:
            texts (Iterable[str]): Raw input texts (already coerced to str).
            batch_size (int): Inference batch size for the pipeline.

        Returns:
            list[str]: One language label per input text. Texts with no
            alphabetic characters after cleaning (empty, digits, punctuation,
            emojis only) fall back to "en".
        """
        # Clean every text first; also normalizes non-str input via str()
        cleaned = [self.clean(str(t)) for t in texts]
        # Default label for texts without any letter: classifier would see ""
        langs = ["en"] * len(cleaned)
        # Only run the model on texts that contain at least one alphabetic char
        idx = [i for i, t in enumerate(cleaned) if any(c.isalpha() for c in t)]
        # Batch inference; truncation=True clips long inputs to the model limit
        for start in tqdm(range(0, len(idx), batch_size), desc="detect", unit="batch"):
            batch_idx = idx[start:start + batch_size]
            preds = self.pipe([cleaned[i] for i in batch_idx], batch_size=batch_size,
                            padding=True, truncation=True)
            # Scatter predictions back to their original positions
            for i, p in zip(batch_idx, preds):
                langs[i] = p["label"]
        return langs
