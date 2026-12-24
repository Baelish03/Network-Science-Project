import pandas as pd
from pathlib import Path
from clean_stopwords import CleanStopwords

ROOT = Path(__file__).resolve().parents[1]
TRAN_DIR = ROOT / "data" / "translated"

def run(input_name: str = "Tranlated-comments.xlsx"):
    data = pd.read_excel(TRAN_DIR / input_name)
    texts = data["translated"].fillna("").astype(str)
    data["cleaned"] = CleanStopwords().clean_many(texts)
    #data.to_excel(TRAN_DIR / output_name, index=False)
    print(data)
    return data

if __name__ == "__main__":
    run()


