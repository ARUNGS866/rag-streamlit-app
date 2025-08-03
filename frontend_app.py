import streamlit as st
from rag import process_urls, generate_answer

# Session state to track if URLs were processed
if 'urls_processed' not in st.session_state:
    st.session_state.urls_processed = False

st.title("Real Estate Research Tool")

# Sidebar for URL inputs
url1 = st.sidebar.text_input("URL 1")
url2 = st.sidebar.text_input("URL 2")
url3 = st.sidebar.text_input("URL 3")

# Placeholder for showing progress/status
placeholder = st.empty()

# Button to process URLs
if st.sidebar.button("Process URLs"):
    urls = [url for url in (url1, url2, url3) if url.strip() != ""]
    if not urls:
        placeholder.warning("⚠️ Please enter at least one URL.")
    else:
        for status in process_urls(urls):
            placeholder.text(status)
        st.session_state.urls_processed = True
        placeholder.success("✅ URLs processed successfully.")

# Input field for query
query = st.text_input("Ask a question:")

# Only allow query if URLs were processed
if query:
    if not st.session_state.urls_processed:
        st.warning("⚠️ Please process URLs first before asking a question.")
    else:
        with st.spinner("Generating answer..."):
            try:
                answer, sources = generate_answer(query)
                st.header("Answer:")
                st.write(answer)

                st.subheader("Sources:")
                for source in sources.split("\n"):
                    st.write(source)
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
