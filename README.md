# Eventure — Feedback Sentiment Analysis Service

Analyses event feedback with DistilBERT (sentiment) and BART (summaries),
then shows a dashboard with charts, keywords, strengths and suggestions.

## Run (two terminals)

**Backend**
```
cd backend
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         # Linux/macOS: cp .env.example .env
python -m uvicorn main:app --reload --port 5001
```
The first start downloads the models (about 1.7 GB) and takes a while.

**Frontend**
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173 and use **Manual Input**.

## Configuration
| File | Variable | Purpose |
|---|---|---|
| backend/.env | MONGODB_URL | Only needed for "Load from MongoDB" |
| backend/.env | ALLOWED_ORIGINS | Frontend URL(s) allowed by CORS (default http://localhost:5173) |
| frontend/.env | VITE_API_URL | Backend URL (default http://localhost:5001) |

## API
- `POST /analyze/manual`  body `{ "feedbacks": [{ "comment": "...", "rating": 1-5 }] }`
  (1-200 feedbacks, comment up to 2000 characters)
- `GET  /analyze/event/{event_id}`  (needs MongoDB)
- `GET  /events`  (needs MongoDB)

## How sentiment is decided
A 3-class model (`cardiffnlp/twitter-roberta-base-sentiment-latest`) returns the
probability of Negative / Neutral / Positive. The most likely class wins; if even
the best class is below 50% (`MIN_CONFIDENCE` in `backend/pipeline.py`) the comment
is called Neutral. Feedbacks without a comment are labelled "No Comment" and are
left out of the sentiment percentages.

The first start downloads this model (about 500 MB) and BART (about 1.6 GB).

## How summaries are written
- **Fewer than 10 comments in a sentiment group:** a theme summary built only from
  the comments ("Students liked the speakers (2 of 5)... Frequent words: ...").
- **10 or more comments (and 120+ words):** BART writes an overview, followed by the
  same theme line. If BART only repeats the first comments back (it was trained on
  news and often does), that overview is discarded and only the theme line is shown.
- Set `USE_BART = False` in `backend/pipeline.py` to skip BART (faster).