# Render backend for Library Book Discovery Agent

Copy this `backend` folder into the root of your existing GitHub repository.

Render Web Service settings:
- Root Directory: `backend`
- Runtime: Python 3
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:api --host 0.0.0.0 --port $PORT`
- Environment variable: `API_ACCESS_TOKEN` = exactly the same token currently configured in Streamlit Community Cloud Secrets.
- Optional: `GEMINI_API_KEY` if you want Gemini-generated explanations. Leave unset to use the local fallback.

After the service is Live, test `/health` and `/docs`. Then update Streamlit Secrets `API_URL` to the new Render URL (without `/ask`) and keep `API_ACCESS_TOKEN` unchanged.

Note: Sentence Transformers/PyTorch downloads a model at startup and can exceed the memory available on Render's free 512 MB instance. If it crashes or is killed for memory, use a larger instance or host inference separately.
