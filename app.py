"""Streamlit host for the demo. The interface itself lives in ui/index.html.

The interface is a two-way component: it can send a typed question back to
Python. Live questions are off unless LIVE_DEMO and an API key are set
(see src/demo.py), so the public demo makes no API calls.
"""
import streamlit as st
import streamlit.components.v1 as components

from src.demo import (MAX_LIVE_PER_DAY, MAX_LIVE_PER_SESSION, REPO_URL, DailyCap,
                      answer_live, clean_question, live_enabled, payload)
from src.sample import ROOT

st.set_page_config(page_title="Supply Chain AI Analytics Assistant", page_icon="📦",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
#MainMenu, header, footer {visibility: hidden;}
.block-container {padding: 0.6rem 0.8rem 0 0.8rem; max-width: 100%;}
/* Fit the window, so the question box is visible without scrolling. */
iframe {height: calc(100vh - 1.6rem) !important;}
</style>""", unsafe_allow_html=True)

demo = components.declare_component("supply_demo", path=str(ROOT / "ui"))


@st.cache_data
def cached_payload(version):
    """version changes whenever the saved reports change, so the cache never serves old data."""
    return payload()


@st.cache_resource
def daily_cap():
    return DailyCap(MAX_LIVE_PER_DAY)


def report_version():
    files = sorted((ROOT / "reports").glob("*")) + sorted((ROOT / "data/llm_cache").glob("*"))
    return tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)


state = st.session_state
state.setdefault("answer", None)
state.setdefault("seen", None)
state.setdefault("asked", 0)

live = live_enabled()
event = demo(data=cached_payload(report_version()), repo=REPO_URL, answer=state.answer,
             live=dict(enabled=live, left=MAX_LIVE_PER_SESSION - state.asked),
             key="demo", default=None)

if event and event.get("nonce") != state.seen:
    state.seen = event["nonce"]
    question = clean_question(event.get("question"))
    billable = live and bool(question)  # an empty question never reaches the model
    if billable and state.asked >= MAX_LIVE_PER_SESSION:
        result = dict(question=event.get("question"),
                      error="You have used all live questions for this session.")
    elif billable and not daily_cap().take():
        result = dict(question=event.get("question"),
                      error="The demo has reached today's limit for live questions. Please try the tested ones.")
    else:
        if billable:
            state.asked += 1  # counted before the call, so an interrupted run cannot skip it
        result = answer_live(question)
    state.answer = dict(result, nonce=event["nonce"])
    st.rerun()
