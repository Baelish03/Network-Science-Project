import torch
#from langdetect import detect, DetectorFactory
from transformers import pipeline
import re
from transformers.utils import logging
import emoji

class Detection:
    def __init__(self, model_ckpt):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        #logging.disable_progress_bar()
        self.pipe = pipeline("text-classification", model=model_ckpt)

    def clean(self, text):
        text = emoji.replace_emoji(text, replace=' ')
        text = re.sub(r'https?://\S+|[@#]\w+', ' ', text)  # URLs, mentions, hashtags
        text = re.sub(r'(\w)\1{2,}', r'\1\1', text)        # "tropppp" -> "tropp"
        return " ".join(text.split())

    def detect_language(self, text):
        cleaned = self.clean(text)
        if not any(c.isalpha() for c in cleaned):  # emojis, punctuation, digits only
            return "en"
        try:
            lang = self.pipe(cleaned, top_k=1, truncation=True)[0]["label"]
        except Exception:
            print("sentence ", cleaned)
            return None

        if lang not in ["en", "it", "fr"]:
            print("lang ", lang,"\t text ", text, "\t repr(cleaned) ", repr(cleaned))
        return lang
