import re
import emoji
import spacy

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])  # tokenizer, tagger, lemmatizer available

URL_RE = re.compile(r"http\S+|www\S+|https\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_SYMBOL = re.compile(r"#")

def normalize_elongations(text: str) -> str:
    # reduce 3+ repeat letters to 2, e.g., "goooood" -> "goood" then to "good" if repeated twice
    return re.sub(r"(.)\1{2,}", r"\1\1", text)

def translate_emojis(text: str) -> str:
    return emoji.demojize(text, language='en')  # ":smiling_face:"

def clean_initial(text: str, remove_hashtag_symbol=True) -> str:
    t = text.lower()
    t = URL_RE.sub("", t)
    t = MENTION_RE.sub("", t)
    if remove_hashtag_symbol:
        t = HASHTAG_SYMBOL.sub("", t)
    return t.strip()

def spacy_pipeline(text: str,
                   do_lemmatize: bool = False,
                   drop_stopwords: bool = False,
                   keep_emojis: bool = False,
                   keep_punct: bool = True,
                   do_normalize_elong: bool = False):
    """
    Pipeline en el orden: tokenizar -> normalizar/enmascarar -> lematizar -> filtrar
    """
    if do_normalize_elong:
        text = normalize_elongations(text)
    if keep_emojis:
        text = translate_emojis(text)
    text = clean_initial(text, remove_hashtag_symbol=True)

    doc = nlp(text)
    tokens = []
    for token in doc:
        t = token.text
        if do_lemmatize:
            t = token.lemma_
        # punctuation/symbol filter
        if not keep_punct and (token.is_punct):
            continue
        # stopwords
        if drop_stopwords and token.is_stop:
            continue
        # skip tokens without word characters (optional)
        if not re.search(r"\w", t):
            continue
        tokens.append(t.lower())
    return " ".join(tokens)
