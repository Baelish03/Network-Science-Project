import torch
from functools import lru_cache
from langdetect import detect, DetectorFactory
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DetectorFactory.seed = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "it": "Helsinki-NLP/opus-mt-it-en",
    "fr": "Helsinki-NLP/opus-mt-fr-en",
}

@lru_cache(maxsize=None)
def _load(lang):
    name = MODELS[lang]
    print("model name ", name)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(DEVICE).eval()
    print("tok ", tok, "\n model ", model)
    return tok, model

def _translate_batch(lang, sentences, batch_size=16):
    tok, model = _load(lang)
    out = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True,
                     truncation=True, max_length=512).to(DEVICE)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=512)
        out += tok.batch_decode(generated, skip_special_tokens=True)
    return out

def translate_to_en(sentence):
    try:
        lang = detect(sentence)
        print(lang)
    except Exception:
        return sentence
    if lang in MODELS:
        return _translate_batch(lang, [sentence])[0]
    return sentence

if __name__ == "__main__":
    print(translate_to_en("Ciao, come va? Tutto bene."))