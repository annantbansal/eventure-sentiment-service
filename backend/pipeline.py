
# backend/pipeline.py

import logging
import os
import re
import math

os.environ.setdefault("NUMEXPR_MAX_THREADS", "4")

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS


# ─── Logging ──────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("eventure.pipeline")


# ─── Initialize Sentiment Analyzer ────────────────────────────

logger.info("Initializing VADER sentiment analyzer...")

sentiment_model = SentimentIntensityAnalyzer()

logger.info("VADER sentiment analyzer ready")


# ─── Sentiment Analysis ───────────────────────────────────────

NO_COMMENT = "No Comment"

# VADER compound score thresholds:
# >=  0.05 : Positive
# <= -0.05 : Negative
# Between  : Neutral

def classify_sentiment(scores: dict) -> tuple:
    """
    Classify sentiment using VADER compound score.

    Returns:
        label: Positive / Negative / Neutral
        probs: VADER positive, neutral and negative proportions
    """

    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"

    elif compound <= -0.05:
        label = "Negative"

    else:
        label = "Neutral"

    probs = {
        "Positive": round(scores["pos"], 4),
        "Neutral": round(scores["neu"], 4),
        "Negative": round(scores["neg"], 4)
    }

    return label, probs


def _no_comment_result() -> dict:
    """
    Empty comments are not counted as neutral feedback.
    """

    return {
        "label": NO_COMMENT,
        "score": 0.0,
        "p_positive": None,
        "probs": None,
        "raw_label": "NONE",
        "raw_score": 0.0
    }


def _result_from_scores(scores: dict) -> dict:
    label, probs = classify_sentiment(scores)

    return {
        "label": label,

        # Highest VADER sentiment proportion.
        # This is not a neural-network confidence score.
        "score": round(max(probs.values()), 4),

        "p_positive": probs["Positive"],

        "probs": probs,

        "raw_label": label.upper(),

        "raw_score": round(abs(scores["compound"]), 4)
    }


def analyze_sentiment(comment: str) -> dict:

    if not comment or comment.strip() == "":
        return _no_comment_result()

    scores = sentiment_model.polarity_scores(comment)

    return _result_from_scores(scores)


def analyze_many(comments: list) -> list:
    """
    Analyze multiple comments while preserving their original order.
    """

    results = []

    for comment in comments:

        if not comment or not comment.strip():
            results.append(_no_comment_result())
            continue

        scores = sentiment_model.polarity_scores(comment)

        results.append(_result_from_scores(scores))

    return results


# ─── Keyword Extraction ───────────────────────────────────────

# Negation words must survive preprocessing:
# "not good" and "good" have different meanings.

NEGATIONS = {
    "not", "no", "never", "nothing",
    "none", "nobody", "hardly", "barely"
}


STOP_WORDS = (set(ENGLISH_STOP_WORDS) - NEGATIONS) | {
    "event", "events", "session", "overall",
    "really", "quite", "just", "also",
    "did", "does", "do", "was", "were"
}


def _normalise(text: str) -> str:

    t = text.lower()

    # Expand contractions.
    t = re.sub(r"n['’]t\b", " not", t)

    # Remove punctuation and digits.
    t = re.sub(r"[^a-z\s]", " ", t)

    # Preserve negation with the following word.
    t = re.sub(
        r"\b(" + "|".join(NEGATIONS) + r")\s+([a-z]+)",
        r"\1_\2",
        t
    )

    return t


def extract_keywords(
    comments: list,
    top_n: int = 5,
    corpus: list = None
) -> list:

    valid = [
        c for c in comments
        if c and c.strip()
    ]

    if not valid:
        return []

    fit_on = [
        c for c in (corpus or valid)
        if c and c.strip()
    ]

    try:

        vectorizer = TfidfVectorizer(
            preprocessor=_normalise,
            stop_words=sorted(STOP_WORDS),
            token_pattern=r"[a-z_]{2,}",
            ngram_range=(1, 1)
        )

        vectorizer.fit(fit_on)

        matrix = vectorizer.transform(valid)

        words = vectorizer.get_feature_names_out()

        scores = matrix.sum(axis=0).A1

        top = sorted(
            zip(words, scores),
            key=lambda x: x[1],
            reverse=True
        )

        top = [
            (word, score)
            for word, score in top
            if score > 0
        ][:top_n]

        return [
            {
                "word": word.replace("_", " "),
                "score": round(float(score), 4)
            }
            for word, score in top
        ]

    except Exception:

        logger.exception("Keyword extraction failed")

        return []


# ─── Feedback Summarization ───────────────────────────────────

# Instead of a large generative model, summaries are created
# using recurring themes and frequently occurring keywords.

def _theme_counts(comments: list, themes: list) -> list:

    out = []

    for roots, _message, short in themes:

        hits = _theme_hits(comments, roots)

        if hits:
            out.append((short, hits))

    return sorted(out, key=lambda x: -x[1])


def _theme_summary(
    comments: list,
    sentiment_label: str,
    keywords: list = None
) -> str:

    n = len(comments)

    noun = "comment" if n == 1 else "comments"

    if n <= 2:

        shown = " | ".join(
            c if len(c) <= 150 else c[:147] + "..."
            for c in comments
        )

        return f"Limited feedback ({n} {noun}): {shown}"

    themes = {
        "Positive": POSITIVE_THEMES,
        "Negative": NEGATIVE_THEMES
    }.get(sentiment_label, [])

    counts = _theme_counts(comments, themes)[:3]

    parts = []

    if counts:

        lead = (
            "Students liked"
            if sentiment_label == "Positive"
            else "Students raised concerns about"
        )

        items = ", ".join(
            f"{short} ({hits} of {n})"
            for short, hits in counts
        )

        parts.append(f"{lead} {items}.")

    else:

        kind = {
            "Positive": "positive",
            "Negative": "negative"
        }.get(sentiment_label, "neutral or mixed")

        parts.append(
            f"{n} {kind} {noun}, with no single recurring theme."
        )

    words = ", ".join(
        k["word"] for k in (keywords or [])[:4]
    )

    if words:
        parts.append(f"Frequent words: {words}.")

    return " ".join(parts)


def summarize_feedbacks(
    comments: list,
    sentiment_label: str,
    keywords: list = None
) -> str:

    if not comments:
        return f"No {sentiment_label.lower()} feedback received."

    return _theme_summary(
        comments,
        sentiment_label,
        keywords
    )


# ─── Health Score ────────────────────────────────────────────

def calculate_health_score(
    avg_rating: float,
    sentiment_dist: dict,
    total: int,
    commented: int
) -> dict:

    """
    Event health score out of 100.

    Rating       : 40%
    Sentiment    : 40%
    Review volume: 20%

    If no written comments exist, rating receives 80%
    and review volume receives 20%.
    """

    rating_score = (avg_rating / 5) * 100

    volume_score = min((total / 20) * 100, 100)

    if commented > 0:

        sentiment_score = (
            sentiment_dist.get("Positive", 0)
            + 0.5 * sentiment_dist.get("Neutral", 0)
        )

        final = (
            0.40 * rating_score
            + 0.40 * sentiment_score
            + 0.20 * volume_score
        )

    else:

        sentiment_score = None

        final = (
            0.80 * rating_score
            + 0.20 * volume_score
        )

    final = round(final, 1)

    if final >= 75:
        health = "Excellent 🟢"

    elif final >= 55:
        health = "Good 🟡"

    elif final >= 35:
        health = "Needs Improvement 🟠"

    else:
        health = "Poor 🔴"

    return {
        "score": final,
        "health": health,
        "rating_score": round(rating_score, 1),
        "sentiment_score": (
            None
            if sentiment_score is None
            else round(sentiment_score, 1)
        ),
        "volume_score": round(volume_score, 1)
    }


# ─── Suggestions Engine ──────────────────────────────────────

def _stem(w: str) -> str:

    for suf in ("ing", "ed", "ly", "es", "s"):

        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]

    return w


def _stems(text: str) -> set:

    return {
        _stem(t)
        for t in re.findall(
            r"[a-z]+",
            _normalise(text).replace("_", " ")
        )
    }


def _theme_hits(comments: list, roots: list) -> int:

    root_stems = {
        _stem(r) for r in roots
    }

    return sum(
        1 for c in comments
        if _stems(c) & root_stems
    )


# Negative themes are searched only in negative comments.

NEGATIVE_THEMES = [

    (
        ["late", "delay", "schedule", "timing", "punctual", "waiting"],
        "⏰ Time Management: delays/lateness were mentioned. Create a strict timeline and stick to it.",
        "time management and delays"
    ),

    (
        ["audio", "sound", "hear", "mic", "microphone", "loud", "volume"],
        "🎤 Audio/Technical: sound problems were reported. Test equipment 30 mins before the event.",
        "audio and sound"
    ),

    (
        ["venue", "space", "crowded", "seating", "hall", "cramped"],
        "🏛️ Venue: space was an issue. Book a larger venue or cap registrations.",
        "venue space and seating"
    ),

    (
        ["food", "refreshment", "lunch", "snack", "water"],
        "🍽️ Refreshments: food/refreshments drew complaints. Plan catering by confirmed headcount.",
        "food and refreshments"
    ),

    (
        ["boring", "dull", "irrelevant", "useless", "repetitive"],
        "📚 Content: topics were not engaging. Survey students on topics before the next event.",
        "boring or irrelevant content"
    ),

    (
        ["unorganized", "disorganized", "chaotic", "chaos", "messy", "confusing", "confusion"],
        "📋 Organization: the event felt chaotic. Assign clear roles to team members.",
        "poor organization"
    ),

    (
        ["disappointing", "disappointed", "expected", "promised", "misleading"],
        "📢 Expectations: the event did not match its promotion. Align announcements with the actual plan.",
        "unmet expectations"
    )

]


# Positive themes are searched only in positive comments.

POSITIVE_THEMES = [

    (
        ["speaker", "guest", "talk", "presenter"],
        "🎙️ Speaker Quality: students praised the speakers. Invite them again.",
        "the speakers"
    ),

    (
        ["organized", "organization", "smooth", "management", "managed"],
        "📋 Organization: students appreciated the management. Document this process.",
        "organization and management"
    ),

    (
        ["learned", "informative", "practical", "helpful", "insightful"],
        "📚 Educational Value: content was practical and helpful. Maintain this standard.",
        "practical, educational content"
    ),

    (
        ["networking", "network", "connection", "community", "met"],
        "🤝 Networking: students valued meeting people. Include structured time for it.",
        "networking"
    )

]


THEME_MIN_SHARE = 0.20


def _match_themes(comments: list, themes: list) -> list:

    n = len(comments)

    if n == 0:
        return []

    needed = max(
        1,
        math.ceil(THEME_MIN_SHARE * n)
    )

    out = []

    for roots, message, _short in themes:

        hits = _theme_hits(comments, roots)

        if hits >= needed:

            out.append(
                f"{message} (mentioned in {hits} of {n} comments)"
            )

    return out


def generate_suggestions(
    positive_comments,
    negative_comments,
    avg_rating,
    sentiment_dist,
    commented
) -> dict:

    suggestions = []
    strengths = []

    neg_pct = sentiment_dist.get("Negative", 0)

    if avg_rating >= 4.0:

        strengths.append(
            "Overall high satisfaction — students genuinely enjoyed this event."
        )

    elif avg_rating >= 3.0:

        strengths.append(
            "Average satisfaction — event was decent but has clear room for improvement."
        )

    else:

        suggestions.append(
            "⚠️ Critical: Overall rating is low. Major improvements needed."
        )

    if commented > 0:

        if neg_pct > 50:

            suggestions.append(
                "🔴 More than half had a negative experience. Conduct a post-event review immediately."
            )

        elif neg_pct > 30:

            suggestions.append(
                "🟡 Significant negative feedback. Fix key pain points before next event."
            )

        elif neg_pct < 15:

            strengths.append(
                "Very few negative reviews — excellent event execution."
            )

    else:

        suggestions.append(
            "💬 No written comments were received. Add a short open question to the feedback form."
        )

    suggestions += _match_themes(
        negative_comments,
        NEGATIVE_THEMES
    )

    strengths += _match_themes(
        positive_comments,
        POSITIVE_THEMES
    )

    suggestions.append(
        "📝 Always: Send feedback form within 24 hours of event ending."
    )

    suggestions.append(
        "📊 Always: Share event analytics with your club team after every event."
    )

    return {
        "strengths": strengths,
        "suggestions": suggestions
    }


# ─── Master Analysis Function ─────────────────────────────────

def run_full_analysis(feedbacks: list) -> dict:

    """
    Input:
        [
            {"comment": "Amazing event", "rating": 5},
            {"comment": "Poor management", "rating": 2}
        ]

    Returns the complete Eventure sentiment analysis.
    """

    comments = [
        f["comment"] for f in feedbacks
    ]

    ratings = [
        f["rating"] for f in feedbacks
    ]

    # Step 1: Analyze individual comments.

    results = analyze_many(comments)

    # Step 2: Separate comments by sentiment.

    positive_comments = [
        comments[i]
        for i, r in enumerate(results)
        if r["label"] == "Positive"
    ]

    negative_comments = [
        comments[i]
        for i, r in enumerate(results)
        if r["label"] == "Negative"
    ]

    neutral_comments = [
        comments[i]
        for i, r in enumerate(results)
        if r["label"] == "Neutral"
    ]

    # Step 3: Calculate review statistics.

    total = len(feedbacks)

    avg_rating = (
        round(sum(ratings) / total, 2)
        if total > 0
        else 0
    )

    # Empty comments are excluded from sentiment percentages.

    commented = (
        len(positive_comments)
        + len(negative_comments)
        + len(neutral_comments)
    )

    def pct(n):
        return (
            round(n / commented * 100, 1)
            if commented
            else 0.0
        )

    sentiment_dist = {

        "Positive": pct(len(positive_comments)),

        "Neutral": pct(len(neutral_comments)),

        "Negative": pct(len(negative_comments))

    }

    # Step 4: Extract keywords.

    all_text = (
        positive_comments
        + negative_comments
        + neutral_comments
    )

    pos_keywords = extract_keywords(
        positive_comments,
        5,
        corpus=all_text
    )

    neg_keywords = extract_keywords(
        negative_comments,
        5,
        corpus=all_text
    )

    neu_keywords = extract_keywords(
        neutral_comments,
        5,
        corpus=all_text
    )

    # Step 5: Generate feedback summaries.

    pos_summary = summarize_feedbacks(
        positive_comments,
        "Positive",
        pos_keywords
    )

    neg_summary = summarize_feedbacks(
        negative_comments,
        "Negative",
        neg_keywords
    )

    neu_summary = summarize_feedbacks(
        neutral_comments,
        "Neutral",
        neu_keywords
    )

    # Step 6: Calculate event health.

    health = calculate_health_score(
        avg_rating,
        sentiment_dist,
        total,
        commented
    )

    # Step 7: Generate actionable insights.

    insights = generate_suggestions(
        positive_comments,
        negative_comments,
        avg_rating,
        sentiment_dist,
        commented
    )

    # Step 8: Return the existing API-compatible structure.

    return {

        "total": total,

        "commented": commented,

        "avg_rating": avg_rating,

        "sentiment_dist": sentiment_dist,

        "per_comment": [
            {
                "comment": comments[i],
                "rating": ratings[i],
                **results[i]
            }
            for i in range(total)
        ],

        "summaries": {

            "positive": pos_summary,

            "negative": neg_summary,

            "neutral": neu_summary

        },

        "keywords": {

            "positive": pos_keywords,

            "negative": neg_keywords,

            "neutral": neu_keywords

        },

        "health": health,

        "insights": insights

    }
