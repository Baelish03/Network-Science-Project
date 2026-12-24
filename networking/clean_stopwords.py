import spacy
import string



class CleanStopwords:
    def __init__(self):
        self.nlp=spacy.load("en_core_web_sm")
        self.nlp.Defaults.stop_words.remove("i")
        self.nlp.Defaults.stop_words.remove("we")


    def clean_stopwords(self, text):
        clean_text = text.replace('\n', ' ').strip()
        doc = self.nlp(clean_text)

        filtered_tokens = [token.text for token in doc if not token.is_stop]
        res = " ".join(filtered_tokens)
        #print(res)
        return res

    def clean_punctation(self, text):
        # Create translation table
        translator = str.maketrans('', '', string.punctuation)

        # Remove punctuation
        clean_text = text.translate(translator)
        #print(clean_text)
        return clean_text

    def replace_double_spaces(self, text):
        return text.replace('  ', ' ')

text='''Data science is the study of data. Like biological sciences is a study of biology, physical sciences, it's the study of physical reactions. Data is real, data has real properties, and we need to study them if we're going to work on them. Data Science involves data and some signs. It is a process, not an event. It is the process of using data to understand too many different things, to understand the world. Let Suppose when you have a model or proposed explanation of a problem, and you try to validate that proposed explanation or model with your data. It is the skill of unfolding the insights and trends that are hiding (or abstract) behind data. It's when you translate data into a story. So use storytelling to generate insight. And with these insights, you can make strategic choices for a company or an institution. We can also define data science as a field that is about processes and systems to extract data of various forms and from various resources whether the data is unstructured or structured. The definition and the name came up in the 1980s and 1990s when some professors, IT Professionals, scientists were looking into the statistics curriculum, and they thought it would be better to call it data science and then later on data analytics derived. '''

cs = CleanStopwords()
text = cs.clean_stopwords(text)
text = cs.clean_punctation(text)
text = cs.replace_double_spaces(text)
print(text)
