import streamlit as st
import os
import time
from pdf_processor import PDFProcessor
from embedder import LocalEmbedder, OpenAIEmbedder, HuggingFaceEmbedder
from rag_chat import RAGChat

BASE_INDEX_DIR = os.path.join(os.getcwd(), 'indexes')
os.makedirs(BASE_INDEX_DIR, exist_ok=True)

MAX_CHAT_PAGES = 5


def init_session_state():
    if 'index_path' not in st.session_state:
        st.session_state['index_path'] = None
    if 'chat_pages' not in st.session_state:
        # list of dicts: {name, history: [ {role, text} ], index_path}
        st.session_state['chat_pages'] = []
    # ensure exactly MAX_CHAT_PAGES slots exist (empty or filled)
    while len(st.session_state['chat_pages']) < MAX_CHAT_PAGES:
        st.session_state['chat_pages'].append({'name': None, 'history': [], 'index_path': None})


def upload_page():
    st.header('Upload PDF / Build Index')
    uploaded = st.file_uploader('Upload PDF', type=['pdf'])
    processor = PDFProcessor()

    st.write('Indexes will be saved to: ', BASE_INDEX_DIR)

    backend = st.selectbox('Embedding backend for this index', ['local-sbert', 'huggingface', 'openai'])
    openai_key = None
    hf_model = None
    if backend == 'openai':
        openai_key = st.text_input('OpenAI API Key (for embeddings)', type='password')
    elif backend == 'huggingface':
        hf_model = st.text_input('HuggingFace model name', value='sentence-transformers/all-MiniLM-L6-v2')

    if uploaded is not None:
        tmp_path = os.path.join(os.getcwd(), 'tmp_upload.pdf')
        with open(tmp_path, 'wb') as f:
            f.write(uploaded.getbuffer())
        text = processor.load(tmp_path)
        chunks = processor.chunk_text(text)
        st.write(f'Created {len(chunks)} chunks')

        index_name = uploaded.name.replace(' ', '_')
        index_folder = os.path.join(BASE_INDEX_DIR, f"{index_name}_{int(time.time())}")

        if st.button('Build index'):
            try:
                if backend == 'local-sbert':
                    embedder = LocalEmbedder()
                elif backend == 'huggingface':
                    embedder = HuggingFaceEmbedder(model_name=hf_model)
                else:
                    if not openai_key:
                        st.error('OpenAI API key is required for OpenAI backend')
                        raise RuntimeError('missing openai key')
                    embedder = OpenAIEmbedder(api_key=openai_key)

                rag = RAGChat(embedder)
                texts_with_meta = [(t, {**m, 'text': t}) for t, m in chunks]
                rag.build_index(texts_with_meta, index_folder)
                st.success('Index built and saved to ' + index_folder)

                # offer to attach to a chat page
                page_select = st.selectbox('Attach this index to chat page', [f'Page {i+1}' for i in range(MAX_CHAT_PAGES)])
                if st.button('Attach to selected page'):
                    page_idx = int(page_select.split()[-1]) - 1
                    st.session_state['chat_pages'][page_idx]['index_path'] = index_folder
                    st.session_state['chat_pages'][page_idx]['name'] = uploaded.name
                    st.success(f'Attached to {page_select}')

            except Exception as e:
                st.error('Failed to build index: ' + str(e))


def chat_page(page_idx: int):
    page = st.session_state['chat_pages'][page_idx]
    st.header(f'Chat Page {page_idx+1}')

    # allow renaming the page
    name = st.text_input('Page name', value=page.get('name') or f'Page {page_idx+1}')
    page['name'] = name

    # show which index is attached
    st.subheader('Index')
    if page.get('index_path'):
        st.write('Attached index:', page['index_path'])
        if st.button('Unload index', key=f'unload_{page_idx}'):
            page['index_path'] = None
            st.experimental_rerun()
    else:
        st.info('No index attached. Build one in Upload page or load an existing index in the sidebar.')

    # LLM backend selection per page
    st.subheader('LLM / Response settings')
    llm_choice = st.selectbox('LLM Backend', ['None', 'OpenAI', 'Local Ollama'], key=f'llm_{page_idx}')
    openai_key = None
    if llm_choice == 'OpenAI':
        openai_key = st.text_input('OpenAI API Key', type='password', key=f'openai_key_{page_idx}')
    use_ollama = (llm_choice == 'Local Ollama')
    ollama_url = st.text_input('Ollama URL', value='http://localhost:11434', key=f'ollama_url_{page_idx}')
    ollama_model = st.text_input('Ollama Model', value='gemma3:1b', key=f'ollama_model_{page_idx}')

    # chat history display
    st.subheader('Conversation')
    history = page.get('history', [])
    chat_container = st.container()
    with chat_container:
        for turn in history:
            if turn['role'] == 'user':
                st.chat_message('user').write(turn['text'])
            else:
                st.chat_message('assistant').write(turn['text'])

    # chat input
    user_input = st.chat_input('Type your message here...')
    if user_input:
        # append user message
        page['history'].append({'role': 'user', 'text': user_input})
        st.chat_message('user').write(user_input)

        # perform retrieval and get answer
        if not page.get('index_path'):
            st.chat_message('assistant').write('No index attached to this page. Attach an index to use retrieval.')
        else:
            # prepare embedder
            # NOTE: embedder choice for query uses the model used to build the index; for simplicity we use local-sbert here
            embedder = LocalEmbedder()
            rag = RAGChat(embedder)
            rag.load_index(page['index_path'])

            with st.spinner('Generating answer...'):
                answer = rag.query(
                    user_input,
                    use_openai_llm=(llm_choice == 'OpenAI'),
                    openai_api_key=openai_key,
                    use_local_ollama=use_ollama,
                    ollama_url=ollama_url,
                    ollama_model=ollama_model
                )

            page['history'].append({'role': 'assistant', 'text': answer})
            st.chat_message('assistant').write(answer)


def sidebar_load_existing():
    st.sidebar.header('Load existing index')
    existing = []
    try:
        existing = [d for d in os.listdir(BASE_INDEX_DIR) if os.path.isdir(os.path.join(BASE_INDEX_DIR,d))]
    except Exception:
        existing = []

    sel = st.sidebar.selectbox('Choose index to attach', [''] + existing)
    if sel:
        page_select = st.sidebar.selectbox('Attach to page', [f'Page {i+1}' for i in range(MAX_CHAT_PAGES)])
        if st.sidebar.button('Attach to page'):
            page_idx = int(page_select.split()[-1]) - 1
            st.session_state['chat_pages'][page_idx]['index_path'] = os.path.join(BASE_INDEX_DIR, sel)
            st.session_state['chat_pages'][page_idx]['name'] = sel
            st.sidebar.success('Attached ' + sel)


def main():
    st.set_page_config(page_title='Local RAG PDF Chat', layout='wide')
    init_session_state()

    pages = ['Upload'] + [f'Chat {i+1}' for i in range(MAX_CHAT_PAGES)]
    choice = st.sidebar.selectbox('Page', pages)

    sidebar_load_existing()

    if choice == 'Upload':
        upload_page()
    else:
        page_idx = int(choice.split()[-1]) - 1
        chat_page(page_idx)


if __name__ == '__main__':
    main()
