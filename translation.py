"""Offline translation to English with Hugging Face seq2seq models.

One model is used per source language. Inference runs on the CPU.
"""

import re
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import emoji
from tqdm.auto import tqdm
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

    def split_pieces(self, text: str) -> list[tuple[str, bool]]:
        """Return (piece, needs_translation) pairs, keeping emojis separate."""
        pieces, last = [], 0
        for m in emoji.emoji_list(text):
            gap = text[last:m["match_start"]]
            pieces += [(s, any(c.isalpha() for c in s)) for s in self.split_sentences(gap)]
            if last and not gap:   # consecutive emojis: keep them together
                pieces[-1] = (pieces[-1][0] + m["emoji"], False)
            else:
                pieces.append((m["emoji"], False))
            last = m["match_end"]
        pieces += [(s, any(c.isalpha() for c in s)) for s in self.split_sentences(text[last:])]
        return pieces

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
        """

        tok, model = self.tok_model[lang]
        out = []
        for i in tqdm(range(0, len(sentences), batch_size), desc=lang, unit="batch"):
            batch = sentences[i:i + batch_size]
            # Pad to the longest sentence in the batch to get a rectangular tensor.
            inputs = tok(batch, return_tensors="pt", padding=True,
                         truncation=True)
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

    def translate_to_en(self, texts: list[str], langs: list[str], batch_size=8) -> list[str]:
        """Translate a collection of texts to English, mixing source languages.

        Each text is split into sentences with `split_sentences`, then all
        sentences of the same source language are translated together in
        batches. Sentences are sorted by length before batching so that
        sentences of similar length share a batch, which reduces padding
        and speeds up inference. Translated sentences are re-joined and put
        back in the original position of their text.

        Texts whose language has no loaded model are left unchanged.

        Args:
            texts: Iterable of texts to translate. Each text is converted
                to `str` before splitting.
            langs: Source language code for each text, in the same order.
                Must have the same length as `texts`. Codes must be keys of
                `self.tok_model` to be translated.
            batch_size: Number of sentences per forward pass, forwarded to
                `translate_batch`.

        Returns:
            A list with the translated texts, in the same order as `texts`.
        """
        out = list(texts)
        for lang in self.tok_model:
            items = [(i, s, tr) for i, (t, l) in enumerate(zip(texts, langs)) if l == lang
            for s, tr in self.split_pieces(str(t))]
            # similar lengths in the same batch = less padding
            order = sorted((k for k, it in enumerate(items) if it[2]),
                           key=lambda k: len(items[k][1]))
            done = self.translate_batch(lang, [items[k][1] for k in order], batch_size)
            result = dict(zip(order, done))
            parts = defaultdict(list)
            for k, (i, s, _) in enumerate(items):
                parts[i].append(result.get(k, s))   # untranslated pieces pass through
            for i, p in parts.items():
                out[i] = " ".join(p)
        return out
