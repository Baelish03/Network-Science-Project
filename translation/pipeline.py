import time
import pandas as pd
from pathlib import Path
from read_data import ReadData
from detection import Detection
from translation import Translation

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TRAN_DIR = ROOT / "data" / "translated"

def run(input_name: str = "Post01_1k_comments.xlsx",
        output_name: str = "Tranlated-comments.xlsx") -> pd.DataFrame:
    start_time = time.time()
    comments = ReadData(RAW_DIR / input_name, skiprows=7,
                        usecols="B, C, D, H",
                        names=["username", "comment", "timestamp", "likes"])
    clean_comments = comments.remove_white_comments().df.head(10)
    time1 = time.time()
    print("READ AND CLEAN TIME: ", time1 - start_time)


    detection_model = "papluca/xlm-roberta-base-language-detection"
    detection = Detection(detection_model)

    clean_comments["lang"] = detection.detect_language(clean_comments["comment"])
    time2 = time.time()
    print("DETECTING LANGUAGE TIME: ", time2 - time1, "\tTOTAL TIME FOR NOW: ", time2 - start_time)

    #print(clean_comments)

    translation_models = {
    "it": "Helsinki-NLP/opus-mt-it-en",
    "fr": "Helsinki-NLP/opus-mt-fr-en",
    "es": "Helsinki-NLP/opus-mt-es-en",
    "pt": "geralt/Opus-mt-pt-en",
    "de": "Helsinki-NLP/opus-mt-de-en",
    "nl": "Helsinki-NLP/opus-mt-nl-en",
    }
    translation = Translation(translation_models)
    clean_comments["translated"] = translation.translate_to_en(
        clean_comments["comment"], clean_comments["lang"])

    print(clean_comments)
    time3 = time.time()
    #print("TRANSLATING TIME: ", time3 - time2, "\tTOTAL TIME: ", time3 - start_time)

    clean_comments.to_excel(TRAN_DIR / output_name, index=False)
    return clean_comments
