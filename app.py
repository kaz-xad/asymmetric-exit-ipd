"""Streamlit entry point. Run with: streamlit run app.py"""

import streamlit as st

from views import lab, story
from visuals import CSS


def main() -> None:
    st.set_page_config(page_title="Asymmetric Exit IPD", page_icon="🚪", layout="wide")
    # Streamlit drops a widget's value when its page is not shown; reassigning keeps it
    for key in (*story.KEEP_KEYS, *lab.KEEP_KEYS):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    page = st.navigation(
        [
            st.Page(story.main, title="Story and live arena", url_path="story", default=True),
            st.Page(lab.main, title="Tournament and evolutionary lab", url_path="lab"),
        ],
        position="top",
    )
    st.html(CSS)
    page.run()


if __name__ == "__main__":
    main()
