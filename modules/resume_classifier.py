import os
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DOMAIN_SEED_CORPUS = [
    (
        "INFORMATION-TECHNOLOGY",
        "python sql git rest api linux networking bash troubleshooting system administration database security active directory",
    ),
    (
        "INFORMATION-TECHNOLOGY",
        "software developer java c++ data structures algorithms backend microservices unit testing postgresql docker",
    ),
    (
        "AI-ML-ENGINEER",
        "machine learning deep learning pytorch tensorflow scikit-learn nlp llm rag langchain prompt engineering neural networks feature engineering",
    ),
    (
        "AI-ML-ENGINEER",
        "generative ai transformers hugging face vector database embeddings model deployment mlops inference latency quantization",
    ),
    (
        "DATA-SCIENTIST",
        "data analysis statistics pandas numpy sql power bi tableau excel hypothesis testing a/b testing regression classification clustering",
    ),
    (
        "DATA-SCIENTIST",
        "predictive modeling exploratory data analysis visualization matplotlib seaborn etl feature selection forecasting",
    ),
    (
        "FULL-STACK-DEVELOPER",
        "javascript typescript react angular vue node.js express html css rest api graphql mongodb postgresql responsive ui",
    ),
    (
        "FULL-STACK-DEVELOPER",
        "frontend backend web application next.js authentication jwt state management api integration testing",
    ),
    (
        "CLOUD-DEVOPS-ENGINEER",
        "aws azure gcp docker kubernetes terraform ansible jenkins github actions ci/cd linux prometheus grafana nginx serverless",
    ),
    (
        "CLOUD-DEVOPS-ENGINEER",
        "infrastructure as code container orchestration cloud architecture observability reliability sla deployment automation",
    ),
    (
        "FINANCE",
        "financial analysis financial modeling accounting budgeting forecasting auditing taxation gst tally risk management banking excel",
    ),
    (
        "FINANCE",
        "portfolio valuation balance sheet cash flow variance analysis reconciliation compliance corporate finance",
    ),
    (
        "BUSINESS-DEVELOPMENT",
        "market research lead generation sales strategy crm salesforce client management negotiation stakeholder management product management",
    ),
    (
        "BUSINESS-DEVELOPMENT",
        "b2b partnerships revenue growth pipeline conversion customer acquisition account strategy go to market",
    ),
    (
        "ENGINEERING",
        "autocad solidworks matlab ansys embedded systems microcontrollers iot vlsi verilog plc scada manufacturing quality control six sigma robotics",
    ),
    (
        "ENGINEERING",
        "cad cam pcb design signal processing thermodynamics lean manufacturing hardware prototyping",
    ),
]

_DEFAULT_CLASSIFIER = None


class ResumeClassifier:
    """TF-IDF + Logistic Regression resume category classifier."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self.model = LogisticRegression(max_iter=1000)
        self.is_trained = False

    def extract_pdf_text(self, pdf_path: str) -> str:
        text_parts = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
        except Exception:
            pass
        return " ".join(text_parts)

    def train_from_samples(self, texts: list[str], labels: list[str]):
        if not texts or not labels or len(texts) != len(labels):
            raise ValueError("Training requires matching non-empty texts and labels.")
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        self.is_trained = True

    def train_model(self, dataset_path: str):
        texts = []
        labels = []

        for category in os.listdir(dataset_path):
            category_path = os.path.join(dataset_path, category)
            if not os.path.isdir(category_path):
                continue

            for file_name in os.listdir(category_path):
                if file_name.endswith(".pdf"):
                    pdf_path = os.path.join(category_path, file_name)
                    text = self.extract_pdf_text(pdf_path)
                    if len(text) > 100:
                        texts.append(text)
                        labels.append(category)

        if not texts:
            raise ValueError(f"No valid training PDFs found in '{dataset_path}'.")

        self.train_from_samples(texts, labels)

    def predict(self, resume_text: str):
        if not self.is_trained:
            raise RuntimeError("ResumeClassifier must be trained before calling predict().")

        X = self.vectorizer.transform([resume_text])
        prediction = self.model.predict(X)[0]
        probability = max(self.model.predict_proba(X)[0])
        return prediction, round(float(probability) * 100, 2)

    def predict_with_margin(self, resume_text: str) -> dict:
        """Return top predicted domain, confidence %, runner-up domain, and probability margin."""
        if not self.is_trained:
            raise RuntimeError("ResumeClassifier must be trained before calling predict_with_margin().")

        if not resume_text or not resume_text.strip():
            return {
                "predicted_domain": "UNKNOWN",
                "confidence_pct": 0.0,
                "runner_up_domain": "UNKNOWN",
                "runner_up_confidence_pct": 0.0,
                "margin_pct": 0.0,
                "probabilities": {},
            }

        X = self.vectorizer.transform([resume_text])
        probs = self.model.predict_proba(X)[0]
        classes = list(self.model.classes_)
        ranked = sorted(
            ((cls, round(float(prob) * 100, 2)) for cls, prob in zip(classes, probs)),
            key=lambda item: item[1],
            reverse=True,
        )

        top_domain, top_conf = ranked[0]
        if len(ranked) > 1:
            runner_domain, runner_conf = ranked[1]
        else:
            runner_domain, runner_conf = "N/A", 0.0

        return {
            "predicted_domain": top_domain,
            "confidence_pct": top_conf,
            "runner_up_domain": runner_domain,
            "runner_up_confidence_pct": runner_conf,
            "margin_pct": round(top_conf - runner_conf, 2),
            "probabilities": dict(ranked),
        }


def get_default_classifier() -> ResumeClassifier:
    """Return a cached TF-IDF + Logistic Regression classifier trained on the domain seed corpus."""
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None or not _DEFAULT_CLASSIFIER.is_trained:
        clf = ResumeClassifier()
        texts = [text for _, text in DOMAIN_SEED_CORPUS]
        labels = [label for label, _ in DOMAIN_SEED_CORPUS]
        clf.train_from_samples(texts, labels)
        _DEFAULT_CLASSIFIER = clf
    return _DEFAULT_CLASSIFIER


def classify_resume_domain(resume_text: str) -> dict:
    """Predict resume domain and confidence margin using the default TF-IDF + LogisticRegression model."""
    clf = get_default_classifier()
    result = clf.predict_with_margin(resume_text)
    result["classifier_mode"] = "TF-IDF + LogisticRegression (Built-In Domain Corpus)"
    return result
