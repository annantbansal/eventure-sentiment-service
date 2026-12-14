# Eventure – Sentiment Analysis Module
## Technical Documentation

**Project:** Eventure – AI-Enhanced Event & Club Management System  
**Module:** Event Feedback Sentiment Analysis  
**Architecture:** React + Node.js/Express + Python/FastAPI  
**Sentiment Technique:** VADER Sentiment Analysis  
**Keyword Extraction:** TF-IDF  
**Deployment:** Render  
**Status:** Integrated and deployed

---

## 1. Introduction

The Eventure Sentiment Analysis Module analyses feedback submitted by students after attending college events.

Its purpose is to help club administrators understand student satisfaction beyond numerical star ratings.

The module processes written feedback and generates:

- Positive, negative and neutral sentiment classifications.
- Overall sentiment distribution.
- Important keywords for each sentiment category.
- Feedback summaries based on recurring themes.
- An overall event health score.
- Strengths and improvement suggestions for future events.

The module is implemented as an independent Python microservice and communicates with Eventure's existing MERN backend through REST APIs.

## 2. Technology Stack and Libraries

| Technology | Purpose |
|---|---|
| Python | Core analysis implementation |
| FastAPI | Python REST API framework |
| Uvicorn | ASGI application server |
| VADER Sentiment | Text sentiment analysis |
| Scikit-learn | TF-IDF keyword extraction |
| NumPy / SciPy | Numerical and scientific dependencies |
| PyMongo | MongoDB access for standalone service routes |
| python-dotenv | Environment variable management |
| Pydantic | API request validation |
| Node.js / Express | Integration with Eventure backend |
| MongoDB / Mongoose | Existing review storage |

### What model is used?

**VADER (Valence Aware Dictionary and sEntiment Reasoner)** is the sentiment-analysis engine.

VADER is a lexicon- and rule-based sentiment analysis tool designed to interpret sentiment in text, including informal language.

It uses a predefined sentiment lexicon and linguistic rules to calculate sentiment polarity.

Important distinction:

- VADER is not a neural network.
- It does not use a transformer architecture.
- It does not require model training for this implementation.
- It does not download large pretrained model weights.

The Python implementation initializes it through:

`SentimentIntensityAnalyzer()`

### Why VADER instead of DistilBERT/RoBERTa?

The earlier implementation relied on heavyweight transformer models and a BART summarization model.

The final implementation uses VADER, TF-IDF and custom Python logic instead.

This significantly reduces deployment complexity, startup time, memory requirements and computational overhead.

## 3. How Sentiment Classification Works

VADER returns four important values for each comment:

- Positive: proportion of positive sentiment.
- Negative: proportion of negative sentiment.
- Neutral: proportion of neutral sentiment.
- Compound: normalized overall sentiment score between -1 and +1.

The final classification uses the compound score.

### Classification thresholds

| Compound Score | Classification |
|---|---|
| Greater than or equal to +0.05 | Positive |
| Between -0.05 and +0.05 | Neutral |
| Less than or equal to -0.05 | Negative |

For example:

**Feedback:** "Amazing event! Everything was excellent."

VADER identifies strong positive language and produces a positive compound score.

**Feedback:** "The event was okay, nothing special."

The compound score can fall below the negative threshold, causing the comment to be classified as negative.

This is an important limitation of rule-based sentiment analysis: the classification depends on the sentiment lexicon and its linguistic rules, not a deep understanding of the event context.

### Important score distinction

The implementation maintains two score fields:

- `score`: Highest of the positive, neutral and negative VADER proportions.
- `raw_score`: Absolute value of the compound score.

Neither should be described as a neural-network confidence score.

## 4. Keyword Extraction Using TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It is a statistical technique used to identify words that are relatively important within a collection of documents.

In Eventure, TF-IDF extracts up to five important keywords separately for:

- Positive feedback.
- Negative feedback.
- Neutral feedback.

### Processing steps

1. Convert text to lowercase.
2. Expand contractions such as "isn't" into "is not".
3. Remove punctuation and digits.
4. Preserve negation words such as not, no and never.
5. Remove common stop words.
6. Apply TF-IDF vectorization.
7. Aggregate keyword scores across comments.
8. Return the top five keywords.

The implementation uses Scikit-learn's `TfidfVectorizer`.

Negation preservation is particularly important because "good" and "not good" have different meanings.

TF-IDF is used for keyword extraction, not sentiment classification.

## 5. Feedback Summarization

The final implementation does not use a generative AI model for summarization.

Instead, it uses a custom theme-based summarization mechanism.

It examines comments belonging to each sentiment category and searches for recurring predefined themes.

### Positive themes

Examples include:

- Speaker quality.
- Event organization.
- Educational value.
- Networking opportunities.

### Negative themes

Examples include:

- Time management and delays.
- Audio and technical issues.
- Venue and seating.
- Food and refreshments.
- Irrelevant or boring content.
- Poor organization.
- Unmet expectations.

The implementation uses predefined keywords, basic stemming and occurrence counting to identify these themes.

For example, if multiple negative comments mention sound, microphone or audio issues, the system can identify an audio/technical concern.

### Small feedback groups

When a sentiment category contains two or fewer comments, the system displays the limited feedback directly instead of pretending that a reliable recurring theme has been established.

For larger groups, it generates a theme-based summary and includes frequently occurring keywords.

**This is extractive/rule-based summarization, not abstractive AI-generated text.**

## 6. Event Health Score

The module calculates an overall event health score out of 100.

It combines three components:

| Component | Weight |
|---|---:|
| Average rating | 40% |
| Sentiment score | 40% |
| Review volume | 20% |

### Calculation

**Rating score:**

`(Average Rating / 5) × 100`

**Volume score:**

`min((Total Reviews / 20) × 100, 100)`

**Sentiment score:**

`Positive Percentage + (0.5 × Neutral Percentage)`

**Final health score:**

`0.40 × Rating Score + 0.40 × Sentiment Score + 0.20 × Volume Score`

If there are no written comments, sentiment is unavailable. In that case, the rating receives 80% weight and review volume receives 20%.

### Health categories

| Score | Classification |
|---|---|
| 75–100 | Excellent |
| 55–74.9 | Good |
| 35–54.9 | Needs Improvement |
| Below 35 | Poor |

The health score is a custom Eventure metric, not a standardized industry measurement.

## 7. Strengths and Improvement Suggestions

The module uses a custom rule-based suggestions engine.

It considers:

- Average event rating.
- Percentage of negative feedback.
- Recurring positive themes.
- Recurring negative themes.
- Availability of written comments.

For example:

- High ratings can produce an overall satisfaction strength.
- A high negative-feedback percentage can trigger an improvement warning.
- Repeated mentions of venue problems can generate a venue-related suggestion.
- Repeated mentions of good speakers can identify speaker quality as a strength.

This makes the output more useful to club administrators than sentiment percentages alone.

## 8. Complete System Architecture

The sentiment module is integrated into Eventure through three major components.

### A. React Frontend

The existing Eventure Event Analytics interface provides the administrator with the sentiment-analysis functionality.

The club administrator initiates the analysis for a particular event.

### B. Node.js / Express Backend

The Node backend acts as the trusted bridge between Eventure's MongoDB database and the Python service.

The route is:

`POST /api/dashboard/event/:id/sentiment`

The route is protected using `protectClub`.

The controller:

1. Validates the event ID.
2. Checks that the requesting club owns the event.
3. Retrieves the event's reviews from MongoDB.
4. Limits the analysis input to 200 reviews.
5. Extracts the comment and rating fields.
6. Sends the feedback to the Python API.
7. Receives the analysis response.
8. Updates each review's sentiment and sentiment score in MongoDB.
9. Returns the complete analysis response to the frontend.

The Python service does not need to access Eventure's review collection for this integration.

### C. Python FastAPI Microservice

The Python service receives feedback through:

`POST /analyze/manual`

Expected request structure:

```json
{
  "feedbacks": [
    {
      "comment": "Amazing event and excellent speakers",
      "rating": 5
    },
    {
      "comment": "Poor sound management",
      "rating": 2
    }
  ]
}
```

The API validates the input using Pydantic and calls:

`run_full_analysis(feedbacks)`

The analysis response is returned to the Node backend.

## 9. End-to-End Data Flow

1. A student submits an event review in Eventure.
2. The review is stored in the existing MongoDB reviews collection.
3. A club administrator opens Event Analytics.
4. The administrator initiates sentiment analysis.
5. The React frontend calls the Node.js sentiment route.
6. Node.js authenticates the club administrator and verifies event ownership.
7. Node.js retrieves the event's reviews.
8. Node.js sends comments and ratings to the Python FastAPI service.
9. Python validates the request.
10. VADER classifies each written comment.
11. TF-IDF extracts keywords.
12. The theme-based engine creates summaries.
13. The health-score engine calculates the event score.
14. The suggestions engine generates strengths and improvement suggestions.
15. Python returns the complete analysis.
16. Node.js updates the corresponding MongoDB review documents.
17. Node.js sends the result to React.
18. Event Analytics displays the analysis to the club administrator.

## 10. API Endpoints

### Python Service

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service health check |
| POST | `/analyze/manual` | Analyze supplied feedback |
| GET | `/analyze/event/{event_id}` | Standalone MongoDB-based analysis |
| GET | `/events` | Retrieve events from the standalone database |

For Eventure's actual production integration, the important endpoint is `/analyze/manual`.

The other two database-based endpoints belong to the standalone service functionality and are not used by Eventure's Node-to-Python integration.

### Node.js Service

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/dashboard/event/:id/sentiment` | Authenticate, fetch reviews, invoke Python analysis and persist results |

## 11. Performance Optimizations

The final implementation includes several optimizations:

- VADER avoids downloading large transformer models.
- Keyword extraction uses lightweight statistical processing.
- Summarization uses predefined themes instead of a large generative model.
- The Python API caches identical feedback requests.
- Cache duration: 600 seconds (10 minutes).
- Maximum cache entries: 50.
- Maximum feedback records per request: 200.
- Maximum comment length accepted by the Python API: 2,000 characters.

The cache uses a SHA-256 hash of the feedback payload as its key.

## 12. Advantages

1. Lightweight compared with transformer-based sentiment models.
2. Faster startup and lower resource consumption.
3. No model training or GPU requirement.
4. Simple deployment on a free cloud instance.
5. Easy integration with the existing MERN architecture.
6. Separate microservice keeps the Python analysis independent of the Node backend.
7. Provides sentiment distribution, keywords, summaries and actionable insights.
8. Existing Eventure review records are updated with sentiment results.
9. Easy to maintain and extend.

## 13. Limitations

### Sentiment analysis limitations

- VADER relies on a predefined sentiment lexicon and rules.
- It may misunderstand sarcasm, irony and indirect criticism.
- It does not understand the complete context of an event.
- Mixed sentiment in one comment can be difficult to classify accurately.
- Hinglish, Hindi and other multilingual feedback are not reliably supported by this English-focused configuration.
- Domain-specific expressions may not be interpreted correctly.

### Keyword extraction limitations

- TF-IDF identifies statistically important words, not necessarily meaningful topics.
- Rare but important phrases may not appear among the top keywords.
- The current implementation uses unigram extraction rather than phrase-level n-grams.

### Summarization limitations

- Summaries rely on predefined themes.
- New or unexpected feedback topics may not be recognized.
- It cannot generate genuinely new explanations or understand nuanced relationships between comments.
- Suggestions are rule-based rather than generated by a reasoning model.

### Health-score limitations

- The weights are manually defined by Eventure.
- Review volume is capped at a maximum contribution of 100.
- A small number of reviews can produce a misleading picture of overall event satisfaction.
- The score should be interpreted as an internal indicator, not an objective measure of event quality.

### Deployment limitations

- The free Render instance can sleep when inactive and may have cold-start delays.
- Free-tier CPU and memory resources are limited.
- The in-memory cache is temporary and is not shared across multiple service instances.
- Identical requests can produce repeated database updates on the Node side even if Python returns a cached result.

## 14. Deployment Configuration

The Python service is deployed independently on Render.

**GitHub repository:**

`https://github.com/annantbansal/eventure-sentiment-service`

**Production API:**

`https://eventure-sentiment-service.onrender.com`

**API documentation:**

`https://eventure-sentiment-service.onrender.com/docs`

**Health endpoint:**

`https://eventure-sentiment-service.onrender.com/health`

### Render configuration

| Setting | Value |
|---|---|
| Runtime | Python |
| Branch | main |
| Root Directory | backend |
| Build Command | pip install -r requirements.txt |
| Start Command | uvicorn main:app --host 0.0.0.0 --port $PORT |
| Instance | Free |

The Eventure Node backend uses the environment variable:

`SENTIMENT_API_URL`

Production value:

`https://eventure-sentiment-service.onrender.com`

For local development, the value remains:

`http://127.0.0.1:5001`

## 15. Source Code Structure

```text
eventure-sentiment-service/
│
├── backend/
│   ├── main.py
│   ├── pipeline.py
│   ├── database.py
│   ├── requirements.txt
│   ├── .env.example
│   └── .gitignore
│
├── docs/
│   └── SENTIMENT_ANALYSIS.md
│
├── .gitignore
└── README.md
```

### Important files

- `main.py`: FastAPI application, routes, validation and caching.
- `pipeline.py`: Sentiment classification, TF-IDF, summaries, health score and suggestions.
- `database.py`: MongoDB access for the standalone service routes.
- `requirements.txt`: Python dependencies.

## 16. Future Improvements

Possible future improvements include:

1. Fine-tune a domain-specific sentiment model using actual Eventure feedback.
2. Add multilingual sentiment analysis if Hindi and Hinglish support is required.
3. Improve sarcasm and mixed-sentiment detection.
4. Introduce phrase-level keyword extraction.
5. Replace predefined summaries with a lightweight abstractive summarization model.
6. Make health-score weights configurable.
7. Add confidence and data-volume indicators to help administrators interpret results.
8. Introduce persistent caching if multiple instances are deployed.
9. Add automated tests for classification, summaries, API validation and MongoDB persistence.

These are future enhancements, not features currently implemented.

## 17. Conclusion

The Eventure Sentiment Analysis Module uses a lightweight hybrid approach combining VADER sentiment analysis, TF-IDF keyword extraction and custom rule-based processing.

Rather than depending on large pretrained transformer models, the final implementation prioritizes deployment simplicity, speed, lower resource consumption and maintainability.

Its integration with the existing MERN architecture allows club administrators to obtain structured feedback insights without changing the underlying review-submission workflow.

The result is a practical sentiment-analysis feature that extends Eventure's event analytics with student satisfaction indicators, recurring feedback themes and improvement suggestions.

---

**Documentation note:** This document describes the lightweight VADER + TF-IDF implementation currently deployed. It does not describe the earlier transformer-based DistilBERT/RoBERTa and BART implementation.