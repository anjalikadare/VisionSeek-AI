# Interview preparation
- CLIP: pretrained dual encoder trained with contrastive learning on image-text pairs. Matching pairs are encouraged to have higher similarity than mismatches.
- Embedding: numerical vector representing semantic features. Both modalities share a space.
- Why normalize? Unit vectors make dot product equal cosine similarity.
- FAISS IndexFlatIP: exact inner product search, not approximate. Search cost grows linearly with gallery size.
- Zero-shot: compare image with candidate text prompts without task-specific training.
- Why caching? Avoid recomputing gallery embeddings when only the query changes. Hashes detect changed content.
- Difference from RAG: retrieval is across image/text modalities; no LLM generation.
- Limitations: prompt sensitivity, bias, fine-grained errors, CPU latency, no calibrated probabilities.

## Suggested resume wording (after running and understanding)
Implemented a local multimodal image retrieval prototype using pretrained CLIP, FAISS and cosine similarity, supporting text-to-image search, image-to-image retrieval and zero-shot classification.
Integrated a Streamlit interface and FastAPI classification endpoint with session-level embedding caching and input validation.

## Make it your own
Run with your own dataset, add a query evaluation table, inspect failure cases, and implement one improvement such as multiple prompts per label. Document your actual contributions and measured results. Do not claim to have trained CLIP or independently written AI-assisted code.
