import streamlit as st
import requests

st.set_page_config(page_title="Diabetes Evidence Assistant", layout="wide")
st.title("Diabetes Evidence Assistant")
st.caption("Research prototype — evidence-grounded knowledge support with risk-aware abstention")
st.warning("Research only. Not a medical device. Do not enter real patient data or use for diagnosis, prescribing, dosing, or emergencies.")

api = st.sidebar.text_input("API URL", "http://localhost:8000").rstrip("/")
role = st.sidebar.selectbox("Mode", ["patient", "clinician", "researcher"])
st.sidebar.caption("Default local configuration uses CPU sample data, not trained Phi-3 inference.")
ratings = {"Helpful": "helpful", "Not helpful": "not_helpful", "Incorrect": "incorrect", "Unsupported": "unsupported"}


def post_json(endpoint, payload, timeout):
    try:
        response = requests.post(endpoint, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError
        return data
    except requests.Timeout:
        st.error("The request timed out. Please try again.")
    except requests.ConnectionError:
        st.error("Cannot reach the local API. Check that the FastAPI server is running.")
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        st.error("The API rejected the request." if status and 400 <= status < 500 else "The API could not complete the request. Please try again.")
    except (requests.RequestException, ValueError):
        st.error("The API returned an invalid response. Please try again.")
    return None


with st.form("question_form"):
    q = st.text_area("Ask a diabetes-related question", height=100, max_chars=4000)
    submitted = st.form_submit_button("Submit", type="primary")

if submitted:
    # Clear previous result when a new question is attempted; never attach feedback to a stale trace.
    st.session_state.pop("result", None)
    st.session_state.pop("saved_feedback", None)
    if not q.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving evidence and applying safety checks..."):
            result = post_json(f"{api}/v1/answer", {"question": q, "user_role": role}, 180)
        if result is not None:
            if not all(key in result for key in ("decision", "answer", "trace_id")):
                st.error("The API response is missing required fields.")
            else:
                st.session_state.result = {"data": result, "api": api, "question": q}

saved = st.session_state.get("result")
if saved:
    data = saved["data"]
    st.divider()
    st.caption(f"Result for: {saved['question']}")
    st.subheader(data["decision"])
    if data["decision"] == "ANSWER":
        st.success(data["answer"])
    else:
        st.warning(data["answer"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Heuristic confidence", f"{data.get('confidence', 0):.3f}")
    c2.metric("Risk class", data.get("risk_class", ""))
    c3.metric("Evidence passages", len(data.get("evidence", [])))
    st.caption("Confidence is a heuristic score, not a calibrated probability.")
    with st.expander("Evidence and trace"):
        for e in data.get("evidence", []):
            st.write(f"**{e.get('title') or e.get('source_id')}** — score {max(e.get('score', 0), e.get('rerank_score', 0)):.3f}")
            st.write(e.get("text", ""))
            st.divider()
        st.code(data["trace_id"])
    st.subheader("Was this result useful?")
    if st.session_state.get("saved_feedback") == data["trace_id"]:
        st.success("Feedback saved. Thank you.")
    else:
        with st.form("feedback_" + data["trace_id"]):
            rating = st.radio("Rating", list(ratings), horizontal=True)
            feedback_submitted = st.form_submit_button("Send feedback")
        if feedback_submitted:
            feedback = post_json(f"{saved['api']}/v1/feedback", {"trace_id": data["trace_id"], "rating": ratings[rating], "comment": ""}, 30)
            if feedback and feedback.get("saved") is True:
                st.session_state.saved_feedback = data["trace_id"]
                st.rerun()
            elif feedback is not None:
                st.error("Feedback was not confirmed. You can retry.")
