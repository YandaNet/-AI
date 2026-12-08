import re
import nltk
from gensim.models import Word2Vec
from nltk.corpus import stopwords
import pyttsx3
import speech_recognition as sr

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 165)

recognizer = sr.Recognizer()


def speak(text: str):
    """Виводить текст у консоль та озвучує його."""
    print(text)
    tts_engine.say(text)
    tts_engine.runAndWait()


def listen_from_mic() -> str | None:
    with sr.Microphone() as source:
        print("\nSpeak now (say a word or 'exit' to quit)...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=4)
        except sr.WaitTimeoutError:
            speak("I didn't hear anything. Try again.")
            return None

    try:
        text = recognizer.recognize_google(audio, language="en-US")
        print(f"You said: {text}")
        return text
    except sr.UnknownValueError:
        speak("Sorry, I could not understand what you said.")
        return None
    except sr.RequestError:
        speak("Speech recognition service is unavailable right now.")
        return None


def preprocess_sentence(sentence: str) -> list[str]:
    words = re.findall(r"[a-z]+", sentence.lower())
    return [w for w in words if w not in stop_words]


corpus_sentences = [
    "Machine learning models learn patterns from large datasets.",
    "Neural networks process information through interconnected layers.",
    "Deep learning is a subfield of machine learning and artificial intelligence.",
    "Natural language processing helps computers understand human language.",
    "Word embeddings represent words as dense vectors in continuous space.",
    "Word2Vec learns semantic word relationships from surrounding context.",
    "Training a model requires clean data, proper features, and careful tuning.",
    "Large datasets improve generalization and reduce overfitting in neural networks.",
    "Python is widely used for data science, machine learning, and automation.",
    "Libraries like Gensim and NLTK simplify text preprocessing and vector modeling.",
    "Tokenization splits text into smaller units such as words or subwords.",
    "Stopwords like the, is, and of are often removed during text cleaning.",
    "Cosine similarity measures how close two word vectors are in vector space.",
    "Semantic similarity groups words with related meanings or shared contexts.",
    "Convolutional neural networks excel at image recognition and computer vision.",
    "Recurrent networks and transformers handle sequential data and language tasks.",
    "Gradient descent optimizes model weights by minimizing a loss function.",
    "Hyperparameters like learning rate, window size, and epochs affect training.",
    "A larger context window captures broader topical relationships between words.",
    "More training epochs help small corpora converge, though too many may overfit.",
    "Evaluation metrics measure accuracy, precision, recall, and ranking quality.",
    "Clean text normalization improves consistency across training and user queries.",
    "Artificial intelligence powers search engines, translators, and recommendation systems.",
    "Feature engineering transforms raw observations into informative numerical inputs.",
    "Vector representations enable fast nearest-neighbor lookup for similar terms.",
    "Domain-specific corpora produce embeddings tailored to specialized vocabulary.",
    "Testing models on unseen words reveals out-of-vocabulary limitations.",
    "Combining text models with speech output creates interactive voice assistants."
]

tokenized_corpus = [preprocess_sentence(s) for s in corpus_sentences]
tokenized_corpus = [tokens for tokens in tokenized_corpus if tokens]

model = Word2Vec(
    sentences=tokenized_corpus,
    vector_size=50,
    window=4,
    min_count=1,
    workers=1,
    sg=1,
    epochs=200,
    seed=42
)

speak("Model is ready. Speak a word or phrase to find 7 similar words, or say exit.")

while True:
    spoken_input = listen_from_mic()
    if not spoken_input:
        continue

    if "exit" in spoken_input.lower().split():
        speak("Goodbye!")
        break

    query_tokens = preprocess_sentence(spoken_input)
    valid_tokens = [token for token in query_tokens if token in model.wv]

    if not valid_tokens:
        speak(f"Sorry, '{spoken_input}' is not in the model vocabulary. Try another word.")
        continue

    query_target = valid_tokens[0] if len(valid_tokens) == 1 else [model.wv[t] for t in valid_tokens]
    similar_words = model.wv.most_similar(query_target, topn=7)

    result_lines = [f"Top 7 similar words for '{' '.join(valid_tokens)}':"]
    spoken_words = []
    for idx, (word, score) in enumerate(similar_words, start=1):
        result_lines.append(f"{idx}. {word} ({score:.3f})")
        spoken_words.append(word)

    print("\n".join(result_lines))
    speak(f"Most similar words are: {', '.join(spoken_words)}.")