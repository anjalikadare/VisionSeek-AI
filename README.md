# VisionSeek AI
A local educational prototype for semantic image retrieval and zero-shot classification using pretrained OpenAI CLIP ViT-B/32.

## Run (Python 3.11 recommended)
Install Git and Python. In a terminal in this folder:
```sh
python -m venv .venv
```
Windows: `.venv\Scripts\activate` (Command Prompt). Linux/macOS: `source .venv/bin/activate`.
```sh
python -m pip install -r requirements.txt
streamlit run app.py
```
First model load downloads weights; internet is required. CPU works but is slower. Upload your own non-sensitive object photos. For API use `uvicorn api:app --host 127.0.0.1 --port 8000` and open http://127.0.0.1:8000/docs. API exposes classification only.

## Architecture
Image gallery -> CLIP image encoder -> L2 normalization -> FAISS inner product index.
Text or image query -> matching CLIP encoder -> normalization -> top-k cosine similarity -> UI.
Classification -> candidate label prompts -> text embeddings -> cosine ranking.
Gallery embeddings are cached in the current Streamlit session using content hashes. No database or model training is required.

## Evaluation
Run `python -m unittest test_engine`. For model evaluation, collect 20-50 own object photos and write expected relevant filenames for 10 queries before searching. Record precision@5 (relevant returned / returned), recall@5 (relevant returned / all relevant) and latency. For classification record correct top-1 / total. Do not claim metrics before measuring. See INTERVIEW.md.

## Attribution and limits
Uses [OpenAI CLIP](https://github.com/openai/CLIP), MIT licensed. Original license and model card preserved in upstream/. This is new application-layer code, not a new CLIP architecture or training implementation. The uploaded repository did not include the actual clip package, so it is installed as a dependency. Intended only for local educational research, not production, surveillance, face recognition or high-stakes decisions. Similarity is not calibrated confidence. English queries only; ambiguous labels and fine-grained objects can produce errors. No model weights or third-party photos bundled.
