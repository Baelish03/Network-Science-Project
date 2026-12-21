import torch
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re
#from transformers.utils import logging


def split_sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p]

class Translation:
    def __init__(self, models):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = models
        #logging.disable_progress_bar()

    @lru_cache(maxsize=None)
    def _load(self, lang):
        name = self.models[lang]
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device).eval()
        return tok, model

    def _translate_batch(self, lang, sentences, batch_size=16):
        tok, model = self._load(lang)
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            inputs = tok(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=512)
            out += tok.batch_decode(generated, skip_special_tokens=True)
        return out

    def translate_to_en(self, sentence, lang):
        if lang == "en":
            return sentence
        if lang not in self.models:
            print("lang1 ", lang,"\t sentence ", sentence, "\t repr(sentence) ", repr(sentence))
            return sentence
        sentences = split_sentences(sentence)
        return " ".join(self._translate_batch(lang, sentences))
