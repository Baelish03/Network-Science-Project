from read_data import ReadData
from translation import Translation
import time
from concurrent.futures import ThreadPoolExecutor

def safe_translate(text, retries=4):
    for i in range(retries):
        try:
            return translate(text)          # your function
        except Exception:
            if i == retries - 1:
                return None                 # mark failure, retry later
            time.sleep(2 ** i)              # backoff for rate limits


if __name__ == "__main__":
    COMMENTS = ReadData("Post01_1k_comments.xlsx", skiprows=7, usecols="B, C, D, H", names=["username", "comment", "timestamp", "likes"])
    CLEAN_COMMENTS = COMMENTS.remove_white_comments()
    CLEAN_COMMENTS = CLEAN_COMMENTS.df

    MODELS = {
    "it": "Helsinki-NLP/opus-mt-it-en",
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    }

    TRANSLATION = Translation(MODELS)
    #print(TRANSLATION.translate_to_en("Ciao, come va? Tutto bene."))
    cols = CLEAN_COMMENTS.select_dtypes(include=["object", "string"]).columns
    print(cols)

    # unique non-null strings across all text columns
    values = CLEAN_COMMENTS[cols].stack().dropna()
    uniques = [v for v in values.unique() if isinstance(v, str) and v.strip()]

    with ThreadPoolExecutor(max_workers=8) as ex:
        mapping = dict(zip(uniques, ex.map(safe_translate, uniques)))

    for c in cols:
        CLEAN_COMMENTS[c] = CLEAN_COMMENTS[c].map(lambda v: mapping.get(v) or v)  # failures keep the original