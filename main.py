import time
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from read_data import ReadData
from detection import Detection
from translation import Translation

if __name__ == "__main__":
    START_TIME = time.time()
    COMMENTS = ReadData("Post01_1k_comments.xlsx", skiprows=7,
                        usecols="B, C, D, H",
                        names=["username", "comment", "timestamp", "likes"])
    CLEAN_COMMENTS = COMMENTS.remove_white_comments()
    CLEAN_COMMENTS = CLEAN_COMMENTS.df
    print("READ AND CLEAN TIME: ", time.time() - START_TIME)

    DETECTION_MODEL = "papluca/xlm-roberta-base-language-detection"
    DETECTION = Detection(DETECTION_MODEL)
    with ThreadPoolExecutor(max_workers=24) as executor:
        CLEAN_COMMENTS["lang"] = list(executor.map(DETECTION.detect_language,
                                                   CLEAN_COMMENTS["comment"]))
    print("DETECTING LANGUAGE TIME: ", time.time() - START_TIME)

    #print(CLEAN_COMMENTS)


    TRANSLATION_MODELS = {
    "it": "Helsinki-NLP/opus-mt-it-en",
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    "es": "Helsinki-NLP/opus-mt-es-en",
    "pt": "geralt/Opus-mt-pt-en",
    "de": "Helsinki-NLP/opus-mt-de-en",
    "nl": "Helsinki-NLP/opus-mt-nl-en",
    }
    TRANSLATION = Translation(TRANSLATION_MODELS)
    #print(TRANSLATION.translate_to_en("Ciao, come va? Tutto bene."))
    with ThreadPoolExecutor(max_workers=24) as executor:
        CLEAN_COMMENTS["tranlated"] = list(tqdm(executor.map(TRANSLATION.translate_to_en,
                                                             CLEAN_COMMENTS["comment"],
                                                             CLEAN_COMMENTS["lang"]),
        total=len(CLEAN_COMMENTS), desc="Translating"))
    print("TRANSLATING TIME: ", time.time() - START_TIME)

    CLEAN_COMMENTS.to_excel("Tranlated-comments.xlsx")
