import torch
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re
#from transformers.utils import logging

class Translation:
    def __init__(self, models):
        self.models = models
        #logging.disable_progress_bar()
        self.tok_model = dict()
        for lang, model_name in models.items():
            tok = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, device_map="cpu")
            self.tok_model[lang] = tok, model
        return None

    def translate_batch(self, lang, sentences, batch_size=16):
        tok, model = self.tok_model[lang]
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            inputs = tok(batch, return_tensors="pt", padding=True,               truncation=True, max_length=512)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=512)
            out += tok.batch_decode(generated, skip_special_tokens=True)
        return out

    def split_sentences(self, text):
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [p for p in parts if p]

    def translate_to_en(self, sentence, lang):
        if lang == "en":
            return sentence
        if lang not in self.models:
            print("lang1 ", lang,"\t sentence ", sentence, "\t repr(sentence) ", repr(sentence))
            return sentence
        sentences = self.split_sentences(sentence)
        return " ".join(self.translate_batch(lang, sentences))
