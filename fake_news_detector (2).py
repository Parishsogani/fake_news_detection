import re
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)
from sklearn.model_selection import train_test_split


DATA = [
    ("Health ministry releases annual report on air quality",
     "The health ministry published its annual report on air quality this week, "
     "noting a gradual change compared to last year. The findings will be "
     "reviewed by policymakers over the coming months.", "REAL"),
    ("Study finds link between sleep patterns and memory",
     "Researchers at a state university conducted a peer-reviewed study on the "
     "relationship between sleep patterns and memory retention. The study was "
     "published in an academic journal after independent review.", "REAL"),
    ("City council approves budget for road repairs",
     "The city council approved a budget allocation for road repairs following "
     "a public consultation. Officials said funds will be distributed over the "
     "next two fiscal years, with quarterly progress reports.", "REAL"),
    ("Central bank keeps interest rates unchanged",
     "The central bank kept its policy rate unchanged this week, citing ongoing "
     "monitoring of inflation. Officials said further adjustments would depend "
     "on upcoming economic data.", "REAL"),
    ("New guidelines published for food safety standards",
     "Health authorities released updated food safety guidelines based on a "
     "review of recent evidence, developed with input from an independent panel "
     "of experts over several months.", "REAL"),
    ("University researchers develop new water filtration method",
     "A team at a research university developed a new low-cost water filtration "
     "method, according to a paper published this week. Further testing is "
     "required before wider application.", "REAL"),
    ("Transportation department announces public transit expansion",
     "The transportation department announced plans to expand public transit "
     "routes in the region. The expansion will be piloted in select areas "
     "before a broader rollout.", "REAL"),
    ("Statistics office reports steady employment growth",
     "Government data released this week shows steady, incremental employment "
     "growth. Analysts note the trend is positive but caution that longer-term "
     "data is needed to confirm it will continue.", "REAL"),
    ("Local hospital opens new pediatric care wing",
     "A local hospital opened a new pediatric care wing this week after a "
     "two-year construction project funded partly by community donations and "
     "a regional health grant.", "REAL"),
    ("Environmental agency updates recycling program guidelines",
     "The environmental agency issued updated guidelines for the regional "
     "recycling program, following feedback from a public comment period held "
     "earlier this year.", "REAL"),
    ("Weather service issues seasonal rainfall outlook",
     "The national weather service released its seasonal rainfall outlook, "
     "projecting near-average precipitation for most regions over the coming "
     "three months.", "REAL"),
    ("School district reports improvement in graduation rates",
     "A school district reported a modest improvement in graduation rates this "
     "year, attributing part of the gain to expanded tutoring programs "
     "introduced two years ago.", "REAL"),
    ("Energy regulator reviews renewable power capacity",
     "The energy regulator released a review of renewable power capacity "
     "additions over the past year, noting steady growth in solar and wind "
     "installations nationwide.", "REAL"),
    ("Agriculture department reports stable crop yields",
     "The agriculture department reported that crop yields remained stable "
     "this season despite mixed weather conditions, based on preliminary "
     "regional survey data.", "REAL"),
    ("Public library system adds digital lending service",
     "The public library system launched a new digital lending service, "
     "allowing residents to borrow e-books and audiobooks through a mobile "
     "app starting this month.", "REAL"),

    ("SHOCKING: Common vegetable secretly linked to memory loss, insiders reveal",
     "You won't believe what they don't want you to know! An anonymous insider "
     "claims a common vegetable has been secretly linked to memory loss for "
     "YEARS. Share this before it gets DELETED!", "FAKE"),
    ("BREAKING: Scientists 'stunned' after discovery no one is talking about",
     "A mysterious discovery has left scientists 'speechless,' according to an "
     "unnamed source. Experts are reportedly too afraid to speak publicly. "
     "Click to find out why!", "FAKE"),
    ("You won't believe what happens when you try this one weird trick",
     "A miracle trick is going viral and doctors HATE it! Thousands claim "
     "instant results overnight. Big companies don't want this secret getting "
     "out. Try it today before it's banned!", "FAKE"),
    ("Government hiding truth about water supply, leaked documents claim",
     "Leaked documents allegedly PROVE officials have known about the issue "
     "for decades and hidden it from the public. Anonymous sources say this is "
     "'just the tip of the iceberg.'", "FAKE"),
    ("This one weird sleep habit is being banned nationwide",
     "Reports say a common sleep habit that 'everyone secretly does' is about "
     "to be BANNED. Critics say the real reason is being hidden from the "
     "public, warning this is just the beginning.", "FAKE"),
    ("Experts 'baffled' as illness cases skyrocket overnight -- coincidence?",
     "Officials are scrambling after cases reportedly skyrocketed overnight "
     "with NO explanation. Conspiracy theorists demand answers that "
     "authorities have so far refused to give.", "FAKE"),
    ("Doctors don't want you to know this simple fact about sugar",
     "A 'secret' fact about sugar has been suppressed for years, insiders "
     "claim. This single discovery could save you thousands, but powerful "
     "industries are working to keep it hidden.", "FAKE"),
    ("Is the water company lying to the public? Sources say yes",
     "Multiple anonymous sources allege the company has been misleading the "
     "public for months. No official has agreed to comment on record, which "
     "insiders say proves a deeper cover-up.", "FAKE"),
    ("Secret government files reveal shocking truth about your phone",
     "Leaked files allegedly show your phone has been doing something no one "
     "expected. Officials refuse to comment, which insiders call 'proof' "
     "something bigger is being hidden.", "FAKE"),
    ("You'll never guess what doctors found hiding in tap water",
     "A viral post claims doctors are 'terrified' of a discovery in tap water "
     "that authorities won't confirm or deny. Thousands are sharing this "
     "before it disappears from the internet.", "FAKE"),
    ("Miracle fruit cures everything, Big Pharma doesn't want you to know",
     "Anonymous sources claim a common fruit can cure numerous ailments "
     "overnight, but pharmaceutical companies are allegedly suppressing the "
     "research to protect profits.", "FAKE"),
    ("Local man discovers 'banned' trick that changes everything overnight",
     "A local man claims he stumbled on a secret trick officials tried to ban. "
     "He says companies are furious and trying to silence him before more "
     "people find out.", "FAKE"),
    ("Shocking leaked memo suggests entire industry is a cover-up",
     "An unverified memo circulating online claims an entire industry has been "
     "hiding the truth for decades. No official source has confirmed the "
     "memo's authenticity.", "FAKE"),
    ("This everyday item is secretly dangerous, and no one is warning you",
     "Anonymous 'insiders' warn that a common household item poses secret "
     "dangers being hidden from consumers by manufacturers desperate to "
     "protect their profits.", "FAKE"),
    ("Authorities refuse to explain mysterious event, fueling wild rumors",
     "An unexplained event has sparked wild online rumors after authorities "
     "declined to comment. Conspiracy forums claim this is 'obvious proof' of "
     "a cover-up.", "FAKE"),
]

df = pd.DataFrame(DATA, columns=["title", "text", "label"])


STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing don down
during each few for from further had has have having he her here how i if in
into is it its itself just me more most my no nor not of off on once only or
other our out over own same she should so some such than that the their them
then there these they this those through to too under until up very was we
were what when where which while who why will with would you your
""".split())


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(words)


df["content"] = (df["title"] + " " + df["title"] + " " + df["text"]).apply(clean_text)


X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
)

vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)


y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="FAKE")
recall = recall_score(y_test, y_pred, pos_label="FAKE")
f1 = f1_score(y_test, y_pred, pos_label="FAKE")

print("=" * 60)
print("FAKE NEWS DETECTION - MODEL EVALUATION")
print("=" * 60)
print(f"Training samples : {X_train_vec.shape[0]}")
print(f"Test samples      : {X_test_vec.shape[0]}")
print(f"Accuracy          : {accuracy:.3f}")
print(f"Precision (FAKE)  : {precision:.3f}")
print(f"Recall (FAKE)     : {recall:.3f}")
print(f"F1-score (FAKE)   : {f1:.3f}")
print("\nDetailed report:")
print(classification_report(y_test, y_pred, digits=3))

cm = confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"])
fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["FAKE", "REAL"]); ax.set_yticklabels(["FAKE", "REAL"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im)
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=150)
print("\nSaved confusion matrix plot to 'confusion_matrix.png'")


def predict_news(title: str, text: str) -> None:
    combined = clean_text(title + " " + title + " " + text)
    features = vectorizer.transform([combined])
    label = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    confidence = proba[list(model.classes_).index(label)]

    print(f"\nTitle      : {title}")
    print(f"Prediction : {label}  (confidence: {confidence * 100:.1f}%)")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("DEMO: Testing the model on new, unseen examples")
    print("=" * 60)

    predict_news(
        "Scientists confirm gradual improvement in regional air quality",
        "A new government report shows measured, gradual improvement in air "
        "quality across the region, based on data collected over the past year."
    )

    predict_news(
        "You won't believe this SHOCKING secret banned overnight",
        "Anonymous insiders claim officials are hiding a shocking secret and "
        "have banned people from talking about it. Share before it's deleted!"
    )

    print("\n" + "=" * 60)
    print("TRY YOUR OWN NEWS (press Enter with empty title to quit)")
    print("=" * 60)

    while True:
        user_title = input("\nEnter news title: ").strip()
        if user_title == "":
            print("Goodbye!")
            break
        user_text = input("Enter news text: ").strip()
        predict_news(user_title, user_text)
