# CheckMerl: AI-Generated Academic Text Detection (Group 07)

Machine learning project for Fundamental of Machine Learning (CADT, 2026).
Tha Bunnaroth · Ki Arifin · Try Bunheng · Sout Panhavon

Classifies English academic text as human-written or AI-generated, paragraph by paragraph,
and explains why. **An estimate, never proof of authorship.**

## Results (texts never seen in training)
| Test | Result |
|---|---|
| Research abstracts (ChatGPT) | 97.9% accuracy, 1.9% of human texts wrongly flagged |
| Student essays (ChatGPT) | 98.7% accuracy, 1.3% wrongly flagged |
| Other AI models (GPT-4, Llama, Mistral, Cohere) | 92.8% accuracy |
| Claude essays (AI never seen) | only 25.3% caught: main limitation |

Full findings: `REPORT_NOTES.md`. Reasons for each choice: `DECISIONS.md`.

## Project layout
| Path | What |
|---|---|
| `src/get_data.py`, `src/get_essays.py` | Download, clean (remove shortcuts), split by title / essay topic |
| `src/features.py` | 15 hand-made writing-style features |
| `src/train.py`, `src/train_v2.py` | Train and tune models (v1: abstracts; v2: abstracts + essays) |
| `src/evaluate.py`, `src/diagnostics.py`, `src/error_analysis.py`, `src/essay_test.py`, `src/eval_segments.py` | Evaluation, overfitting and learning curves, error analysis, out-of-domain test, AI-share accuracy |
| `notebooks/01_eda.ipynb` | Exploratory data analysis |
| `backend/` | FastAPI API (`/api/analyze`, `/api/analyze-file`, `/api/model-info`) and tests |
| `frontend/` | React + Vite + Tailwind website |
| `app/config.json` | Which model the app uses (`v2_logreg`) |

## Reproduce the experiments
```
pip install -r requirements.txt
python src/get_data.py          # abstracts + RAID test sets
python -m src.get_essays        # student essays
python -m src.train             # v1 models
python -m src.evaluate          # validation; add --final for test sets (once)
python -m src.train_v2          # v2 models + comparison
```
`data/processed/` is committed, so the exact same splits are used by everyone.
`models/mlp.joblib` (74 MB) is not committed; `python -m src.train` rebuilds it.

## Run the app locally
```
python -m uvicorn backend.main:app --port 8000     # API, docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev           # website at http://localhost:5173
python -m pytest backend -q                         # 20 backend tests
```

## Deploy (backend on Render, frontend on Vercel)
**Backend (Render):** New > Blueprint > this repository (uses `render.yaml` and the backend-only
`Dockerfile`). In the dashboard set `ALLOWED_ORIGINS` to the frontend address, e.g.
`https://checkmerl.vercel.app`. Health check: `/api/health`.
The free plan sleeps after 15 minutes idle; the first request then takes 30-60 s
(the website shows a "waking up" message). Open the site a few minutes before a demo.

**Frontend (Vercel):** import the repository, Root Directory `frontend`, framework Vite.
Environment variable `VITE_API_URL` = the Render address, e.g. `https://checkmerl-api.onrender.com`.

`requirements-deploy.txt` pins exact versions: the model must load with scikit-learn 1.9.1.
Local container test: `docker build -t checkmerl-api . && docker run -p 8000:8000 checkmerl-api`

## Data sources
- [ChatGPT-Research-Abstracts](https://huggingface.co/datasets/NicolaiSivesind/ChatGPT-Research-Abstracts)
- [Ghostbuster](https://github.com/vivek3141/ghostbuster-data) (Verma et al., 2024)
- [RAID](https://huggingface.co/datasets/liamdugan/raid) (Dugan et al., 2024)
