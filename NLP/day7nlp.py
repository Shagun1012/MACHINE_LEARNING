import re
import string
import nltk
nltk.download('')
nltk.download('wordnet')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger_eng')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize ,sent_tokenize
def clean_text(text):
    text = text.lower()                                                 # 1. lowercase
    text = re.sub(r"https?:\S+|www\.\S+", "", text)                    # 2. remove URLs
    text = re.sub(r"<.*?>", "", text)                                   # 3. remove HTML tags
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)       # 4. punctuation
    text = re.sub(r"\d+", "", text)                                     # 5. remove digits
    text = re.sub(r"\s+", " ", text).strip()                            # 6. extra whitespace
    
    return text

sample = "OMG!!! I LOVED the movie... Visit https://reviews.com/123"
print(clean_text(sample))
# -> "omg i loved the movie visit"


paragraph="Natural Language Processing is amazing.It powers chatbots and  "
print(sent_tokenize(paragraph))
print(word_tokenize(paragraph))


stop_words = set(stopwords.words("english"))
def remove_stopwords(tokens):
    return [t for t in tokens if t not in stop_words]

from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = ["studies", "studying", "caring", "flies", "better", "running"]

print("Steaming sample words:")
for w in words:
    print(w, "-->", stemmer.stem(w))

print("\nstemming rem_stop_w:")
if 'rem_stop_w' in globals():
    for w in rem_stop_w:
        print(w, "-->", stemmer.stem(w))
else:
    print("rem_stop_w is not defined")

from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
import nltk

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

words = ["studies", "studying", "caring", "flies", "better", "running"]
tagged = nltk.pos_tag(words)

for word, tag in tagged:
    print(word, "->", lemmatizer.lemmatize(word, get_wordnet_pos(tag)))

from sklearn.feature_extraction.text import CountVectorizer

corpus = ["I love NLP", "I love Python", "NLP loves Python too"]

vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(corpus)

print(vectorizer.get_feature_names_out())
# -> ['love' 'loves' 'nlp' 'python' 'too' ...]

print(bow_matrix.toarray())
# -> [[1 1 0 1 0 0]
#     [1 1 0 0 1 0]
#     [0 0 1 1 1 1]]

from sklearn.feature_extraction.text import TfidfVectorizer

corpus = ["I love NLP", "I love python", "NLP loves python too"]

tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)

import pandas as pd

df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)

print(df.round(2))


from gensim.models import Word2Vec 

model = Word2Vec(sentences=sentences, vector_size=50, window=3, min_count=1)
print(model.wv["movie"][:10]) # dense vector for the word "movie"
print(model.wv.most_similar("great")) # words used in similar contexts

data = [
    ("I absolutely loved this movie, the acting was fantastic!", 1),
    ("What a wonderful, heart-warming story. Highly recommended.", 1),
    ("Best purchase I have made this year, works perfectly.", 1),
    ("The customer service was excellent and very friendly.", 1),
    ("An outstanding performance by the entire cast, truly brilliant.", 1),
    ("I am so happy with this product, it exceeded my expectations!", 1),
    ("A masterpiece of storytelling, I laughed and cried.", 1),
    ("Great value for money and super fast delivery.", 1),
]
df = pd.DataFrame(data, columns=["text", "label"])
df["sentiment"] = df["label"].map({1: "Positive", 0: "Negative"})
df