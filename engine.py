import numpy as np
from PIL import Image
from io import BytesIO


def read_image(data):
    if len(data) > 10 * 1024 * 1024:
        raise ValueError('Image exceeds 10 MB')
    with Image.open(BytesIO(data)) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError('Image dimensions too large')
        return image.convert('RGB')


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    return np.ascontiguousarray(values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12))


class VisionEngine:
    def __init__(self):
        import torch
        import clip
        self.torch, self.clip = torch, clip
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model, self.preprocess = clip.load('ViT-B/32', device=self.device)
        self.model.eval()

    def images(self, images):
        batch = self.torch.stack([self.preprocess(i) for i in images]).to(self.device)
        with self.torch.inference_mode():
            return normalize(self.model.encode_image(batch).float().cpu().numpy())

    def texts(self, texts):
        tokens = self.clip.tokenize(texts, truncate=True).to(self.device)
        with self.torch.inference_mode():
            return normalize(self.model.encode_text(tokens).float().cpu().numpy())

    def classify(self, image, labels):
        if not 2 <= len(labels) <= 30:
            raise ValueError('Provide 2 to 30 distinct labels')
        prompts = [f'a photo of a {label}' for label in labels]
        scores = (self.images([image]) @ self.texts(prompts).T)[0]
        return sorted(zip(labels, map(float, scores)), key=lambda x: -x[1])


class Gallery:
    def __init__(self, vectors):
        import faiss
        vectors = normalize(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, k=5):
        scores, ids = self.index.search(normalize(query), min(k, self.index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
