# PaperCritic (Streamlit)

PaperCritic is now a Streamlit plagiarism analysis app built on the same core logic in `plag_algo.py`.

## What Stayed The Same

- `KlarityCheck` plagiarism engine logic is unchanged.
- `AuthentiText` rewrite provider fallback logic is unchanged.
- `EduReplica` long-document chunk strategy is unchanged.
- Supported file types stay the same: `.txt`, `.docx`, `.pdf`.

## What Changed

- Tkinter UI was replaced with Streamlit UI in `Plagiarism_Checker.py`.
- Original desktop UI is preserved as `Plagiarism_Checker_tkinter_legacy.py`.

## Project Files

- `Plagiarism_Checker.py`: Streamlit app entrypoint
- `plag_algo.py`: retrieval + similarity engine (unchanged core)
- `Plagiarism_Checker_tkinter_legacy.py`: original Tkinter UI backup
- `.env.example`: environment variable template
- `requirements.txt`: Python dependencies

## Local Setup

1. Create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Create `.env` from `.env.example` and fill keys as needed.

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
GROQ_API_KEY=your_groq_api_key_here
TOGETHER_API_KEY=your_together_api_key_here
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct:free
GROQ_MODEL=llama-3.1-8b-instant
TOGETHER_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
SERPAPI_API_KEY=your_serpapi_api_key_here
SERPAPI_ENGINE=google
SERPAPI_HL=en
SERPAPI_GL=us
```

4. Run the app.

```powershell
streamlit run Plagiarism_Checker.py
```

## Deploy Options

### Streamlit Community Cloud

1. Push this folder to GitHub.
2. In Streamlit Community Cloud, create a new app from your repo.
3. Set app file path to `Plagiarism_Checker.py`.
4. Add secrets in Streamlit settings (`OPENAI_API_KEY`, `SERPAPI_API_KEY`, etc.).
5. Deploy.

### Render / Heroku-Style Platforms

Use this start command:

```bash
streamlit run Plagiarism_Checker.py --server.address=0.0.0.0 --server.port=$PORT
```

A `Procfile` is included for this command.

## Notes

- If no AI key is available, rewrite features fall back to local rewriting behavior.
- If no `SERPAPI_API_KEY` is provided, SerpApi fallback is skipped.
- For scanned PDFs without selectable text, extraction quality depends on OCR quality.
