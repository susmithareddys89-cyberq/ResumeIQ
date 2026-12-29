"""TF-IDF + cosine similarity between resume and job description text."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.text_preprocessor import preprocess_text


def calculate_text_similarity(resume_text: str, job_description_text: str) -> float:
    """Return TF-IDF cosine similarity as a percentage between 0 and 100."""
    resume_clean = preprocess_text(resume_text)
    jd_clean = preprocess_text(job_description_text)
    if not resume_clean or not jd_clean:
        return 0.0

    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        vectors = vectorizer.fit_transform([resume_clean, jd_clean])
        score = float(cosine_similarity(vectors[0], vectors[1])[0][0])
    except ValueError:
        # Empty vocabulary (e.g. only stop words or punctuation).
        return 0.0

    return round(float(np.clip(score, 0.0, 1.0)) * 100, 2)
