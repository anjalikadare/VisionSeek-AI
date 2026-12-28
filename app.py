import hashlib
import streamlit as st
from engine import VisionEngine, Gallery, read_image
import numpy as np

st.set_page_config(page_title='VisionSeek AI', page_icon='🔎')
st.title('VisionSeek AI')
st.caption('Local research demo • CLIP + FAISS • English queries')

@st.cache_resource
def load_engine():
    return VisionEngine()

mode = st.radio('Mode', ['Text to image', 'Image to image', 'Zero-shot classification'])
try:
    if mode == 'Zero-shot classification':
        file = st.file_uploader('Image', type=['jpg','jpeg','png'])
        raw = st.text_input('Candidate labels', 'dog, cat, bicycle')
        if st.button('Classify') and file:
            labels = list(dict.fromkeys(x.strip() for x in raw.split(',') if x.strip()))
            for label, score in load_engine().classify(read_image(file.getvalue()), labels):
                st.write(f'{label}: {score:.3f} cosine similarity')
    else:
        files = st.file_uploader('Gallery (up to 50 images)', type=['jpg','jpeg','png'], accept_multiple_files=True)
        query = st.text_input('Describe an image') if mode == 'Text to image' else st.file_uploader('Query image', type=['jpg','jpeg','png'])
        k = st.slider('Results', 1, 10, 5)
        if st.button('Search') and files and query:
            if len(files) > 50:
                raise ValueError('Maximum 50 gallery images')
            data = [f.getvalue() for f in files]
            key = tuple(hashlib.sha256(b).hexdigest() for b in data)
            images = [read_image(b) for b in data]
            model = load_engine()
            if st.session_state.get('gallery_key') != key:
                vectors = np.concatenate([model.images(images[i:i+8]) for i in range(0,len(images),8)])
                st.session_state.gallery = Gallery(vectors)
                st.session_state.gallery_key = key
            vector = model.texts([query]) if mode == 'Text to image' else model.images([read_image(query.getvalue())])
            for i, score in st.session_state.gallery.search(vector, k):
                st.image(images[i], caption=f'{files[i].name} | similarity {score:.3f}', width=300)
except Exception as exc:
    st.error(str(exc))
