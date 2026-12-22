"""Offline translation to English with Hugging Face seq2seq models.

One model is used per source language. Inference runs on the CPU.
"""

import re
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
#from transformers.utils import logging

class Translation:
    """Translate text to English using a dedicated model for each language.

    Attributes:
        models: Mapping from source language code (e.g. "it") to the name or
            local path of a model that translates that language into English.
        tok_model: Mapping from language code to its loaded
            (tokenizer, model) pair.
    """
    def __init__(self, models : dict[str, str]) -> None:
        """Load every tokenizer and model up front.

        Loading is done once here, so later translations do not pay the cost.
        Memory use grows with the number of languages.

        Args:
            models: Mapping from language code to model name or path.
        """
        self.models = models
        #logging.disable_progress_bar()
        self.tok_model = {}
        for lang, model_name in models.items():
            tok = AutoTokenizer.from_pretrained(model_name)
            # device_map requires the `accelerate` package.
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, device_map="cpu")
            self.tok_model[lang] = tok, model

    def translate_batch(self, lang: str, sentences: list[str], batch_size: int = 16) -> list[str]:
        """Translate a list of sentences, processing them in batches.

        Args:
            lang: Source language code. Must be a key of `self.tok_model`.
            sentences: Sentences to translate.
            batch_size: Number of sentences per forward pass. Larger values
                can be faster but use more memory.

        Returns:
            The translations, in the same order as the input.

        Raises:
            KeyError: If no model was loaded for `lang`.

        Note:
            Inputs longer than 512 tokens are silently truncated.
        """
        tok, model = self.tok_model[lang]
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            # Pad to the longest sentence in the batch to get a rectangular tensor.
            inputs = tok(batch, return_tensors="pt", padding=True,
                         truncation=True, max_length=512)
            # Inference only: no gradients are needed.
            with torch.no_grad():
                generated = model.generate(**inputs)
            # Convert token IDs back to text, dropping padding and end markers.
            out += tok.batch_decode(generated, skip_special_tokens=True)
        return out

    def split_sentences(self, text: str) -> list[str]:
        """Split text into sentences after '.', '!' or '?' followed by whitespace.

        This is a simple heuristic: it also splits after abbreviations
        ("Dr. Rossi") and does not recognise punctuation such as '。'.

        Args:
            text: Text to split.

        Returns:
            The non-empty sentences.
        """
        # The lookbehind keeps the punctuation attached to its sentence.
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [p for p in parts if p]

    def translate_to_en(self, sentence: str, lang: str) -> str:
        """Translate a text into English.

        Args:
            sentence: Text to translate; it may contain several sentences.
            lang: Source language code.

        Returns:
            The English translation. The input is returned unchanged if it is
            already English or if no model is available for `lang`.

        Note:
            Sentences are joined with single spaces, so the original line
            breaks are lost.
        """
        if lang == "en":
            return sentence
        # Unsupported language: fall back to the original text without an error.
        if lang not in self.models:
            #print("lang1 ", lang,"\t sentence ", sentence, "\t repr(sentence) ", repr(sentence))
            return sentence
        sentences = self.split_sentences(sentence)
        return " ".join(self.translate_batch(lang, sentences))
