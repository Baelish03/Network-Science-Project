from read_data import ReadData
from translation import Translation
import time
from concurrent.futures import ThreadPoolExecutor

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

    with ThreadPoolExecutor(max_workers=12) as executor:
        CLEAN_COMMENTS["comment"] = list(executor.map(TRANSLATION.translate_to_en, CLEAN_COMMENTS["comment"]))
    #print(CLEAN_COMMENTS)

    # FAI UNA ROBA: DIVIDI DETECTION E TRANSLATION, PARALLELIZZATE ENTRAMBE, PRIMA DETECTION E SALVA LE LINGUE TROVATE CHE PUÒ ESSERE UTILE PER L'ANALISI DATI