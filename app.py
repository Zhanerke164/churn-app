import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", layout="centered")

# ---------- style ----------
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #071a3d 0%, #0d2f6b 50%, #1a56b8 100%);
    background-attachment: fixed;
}
h1, h2, h3, p, label, [data-testid="stWidgetLabel"] p {color: #ffffff !important;}
[data-testid="stMetricLabel"] p {color: #b9cdf0 !important;}
[data-testid="stMetricValue"] {color: #ffffff !important;}

.hero {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 40px 32px; border-radius: 20px; margin-bottom: 24px;
}
.hero h1 {font-size: 42px; margin: 0 0 10px 0;}
.hero p {color: #d6e4ff !important; font-size: 18px; margin: 0;}
.label {
    display: inline-block; background: #38bdf8; color: #071a3d !important;
    font-size: 12px; font-weight: 700; letter-spacing: 1px;
    padding: 4px 10px; border-radius: 20px; margin-bottom: 14px;
}
.card {
    background: rgba(255, 255, 255, 0.07); border-radius: 16px; padding: 20px;
    border: 1px solid rgba(255, 255, 255, 0.15); height: 100%;
}
.card h3 {color: #38bdf8 !important; font-size: 18px; margin: 0 0 8px 0;}
.card p {color: #d6e4ff !important; font-size: 15px; margin: 0;}
.step {
    background: rgba(255, 255, 255, 0.06); border-left: 4px solid #38bdf8;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
    color: #ffffff;
}
.small {color: #9fb6dd !important; font-size: 13px;}

.stButton > button {
    border-radius: 10px; border: 1px solid rgba(255, 255, 255, 0.4);
    background: rgba(255, 255, 255, 0.08); color: #ffffff;
}
.stButton > button:hover {border-color: #38bdf8; color: #38bdf8;}
.stButton > button[kind="primary"] {
    background: #38bdf8; color: #071a3d; border: none; font-weight: 700;
}
.stButton > button[kind="primary"]:hover {background: #7dd3fc; color: #071a3d;}

.result-leave, .result-stay {border-radius: 16px; padding: 24px; text-align: center;}
.result-leave {background: #ffe4e1; border: 2px solid #e5484d;}
.result-stay {background: #dcfce7; border: 2px solid #22a55a;}
.result-leave h2 {color: #b4232a !important; margin: 0;}
.result-stay h2 {color: #15803d !important; margin: 0;}
.result-leave p, .result-stay p {color: #333333 !important; margin: 8px 0 0 0;}
</style>
""", unsafe_allow_html=True)

model = joblib.load("model.joblib")

# ---------- form values ----------
# a typical customer who stays (also used as default values)
STAY = {
    "complains": "No", "status": "Active", "tariff": "Pay as you go",
    "age_group": 3, "charge": 1, "subscription": 32, "call_failure": 7,
    "seconds": 4500, "frequency": 70, "sms": 70, "distinct": 23, "value": 470.0,
}
# a typical customer who leaves
LEAVE = {
    "complains": "Yes", "status": "Non-active", "tariff": "Pay as you go",
    "age_group": 3, "charge": 0, "subscription": 32, "call_failure": 7,
    "seconds": 300, "frequency": 5, "sms": 2, "distinct": 3, "value": 30.0,
}

if "page" not in st.session_state:
    st.session_state.page = "home"
if "form" not in st.session_state:
    st.session_state.form = dict(STAY)
if "v" not in st.session_state:
    st.session_state.v = 0


def go(page):
    st.session_state.page = page


def load_example(example):
    st.session_state.form = dict(example)
    st.session_state.v += 1   # new widget keys, so the form shows the new values


f = st.session_state.form
v = st.session_state.v

# =====================================================================
# HOME PAGE
# =====================================================================
if st.session_state.page == "home":
    st.markdown("""
    <div class="hero">
        <span class="label">MACHINE LEARNING PROJECT</span>
        <h1>Customer Churn Predictor</h1>
        <p>Find out which mobile customers are about to leave their operator,
        so the company can help them before they go.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="card"><h3>The problem</h3>
        <p>Every customer who leaves costs the operator money. Keeping a customer
        is cheaper than finding a new one.</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="card"><h3>The data</h3>
        <p>Iranian Churn Dataset (UCI): 2,850 real customers after cleaning,
        12 months of usage data.</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="card"><h3>The model</h3>
        <p>KNN (k = 5): it compares a customer with the 5 most similar customers
        and predicts what most of them did.</p></div>""", unsafe_allow_html=True)

    st.write("")
    st.subheader("How good is the model?")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("F1 (churn)", "0.818")
    m2.metric("Recall", "83%")
    m3.metric("Precision", "80%")
    m4.metric("Accuracy", "94%")
    st.markdown('<p class="small">Out of every 100 customers who really leave, '
                'the model finds 83. Results on the test set (570 customers).</p>',
                unsafe_allow_html=True)

    st.subheader("How it works")
    st.markdown('<div class="step"><b>1.</b> Enter the customer\'s details: '
                'complaints, status, calls, SMS and more.</div>', unsafe_allow_html=True)
    st.markdown('<div class="step"><b>2.</b> Click <b>Predict</b>.</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="step"><b>3.</b> See if the customer will '
                '<b>stay</b> or <b>leave</b>.</div>', unsafe_allow_html=True)

    st.write("")
    st.button("Start prediction", type="primary", use_container_width=True,
              on_click=go, args=("predict",))

    st.markdown('<p class="small">Team 2 · Mukhametzhan Zhanerke, Chupin Arseniy · '
                'Introduction to Machine Learning, KBTU</p>', unsafe_allow_html=True)

# =====================================================================
# PREDICTION PAGE
# =====================================================================
else:
    st.button("← Back to home", on_click=go, args=("home",))
    st.title("Predict churn")
    st.write("Enter the details of a customer, or load an example.")

    e1, e2 = st.columns(2)
    e1.button("Example: customer who leaves", on_click=load_example, args=(LEAVE,),
              use_container_width=True)
    e2.button("Example: customer who stays", on_click=load_example, args=(STAY,),
              use_container_width=True)

    yes_no = ["No", "Yes"]
    statuses = ["Active", "Non-active"]
    tariffs = ["Pay as you go", "Contractual"]

    st.subheader("Customer info")
    col1, col2 = st.columns(2)
    with col1:
        complains = st.selectbox("Did the customer complain?", yes_no,
                                 index=yes_no.index(f["complains"]), key=f"complains{v}")
        status = st.selectbox("Status", statuses,
                              index=statuses.index(f["status"]), key=f"status{v}")
        tariff = st.selectbox("Tariff Plan", tariffs,
                              index=tariffs.index(f["tariff"]), key=f"tariff{v}")
    with col2:
        age_group = st.slider("Age Group (1 = youngest, 5 = oldest)", 1, 5,
                              f["age_group"], key=f"age{v}")
        charge = st.slider("Charge Amount (0 = lowest, 10 = highest)", 0, 10,
                           f["charge"], key=f"charge{v}")
        subscription = st.number_input("Subscription Length (months)", 0, 60,
                                       f["subscription"], key=f"sub{v}")

    st.subheader("Usage")
    col3, col4 = st.columns(2)
    with col3:
        seconds = st.number_input("Seconds of Use", 0, 20000, f["seconds"], key=f"sec{v}")
        frequency = st.number_input("Frequency of use (calls)", 0, 300, f["frequency"],
                                    key=f"freq{v}")
        sms = st.number_input("Frequency of SMS", 0, 600, f["sms"], key=f"sms{v}")
    with col4:
        distinct = st.number_input("Distinct Called Numbers", 0, 100, f["distinct"],
                                   key=f"dist{v}")
        call_failure = st.number_input("Call Failures", 0, 50, f["call_failure"],
                                       key=f"fail{v}")
        value = st.number_input("Customer Value", 0.0, 2500.0, f["value"], key=f"val{v}")

    st.write("")
    if st.button("Predict", type="primary", use_container_width=True):
        avg_call = seconds / frequency if frequency > 0 else 0

        X = pd.DataFrame([{
            "Call Failure": call_failure,
            "Complains": 1 if complains == "Yes" else 0,
            "Subscription Length": subscription,
            "Charge Amount": charge,
            "Seconds of Use": seconds,
            "Frequency of use": frequency,
            "Frequency of SMS": sms,
            "Distinct Called Numbers": distinct,
            "Age Group": age_group,
            "Tariff Plan": 1 if tariff == "Contractual" else 0,
            "Status": 1 if status == "Non-active" else 0,
            "Customer Value": value,
            "Avg Call Duration": avg_call,
        }])
        X = X[model.feature_names_in_]

        prediction = model.predict(X)[0]

        if prediction == 1:
            st.markdown("""<div class="result-leave"><h2>This customer will LEAVE</h2>
            <p>Churn = 1. The customer care team should contact this customer
            and offer help or a better deal.</p></div>""", unsafe_allow_html=True)
        else:
            st.markdown("""<div class="result-stay"><h2>This customer will STAY</h2>
            <p>Churn = 0. No action is needed right now.</p></div>""",
                        unsafe_allow_html=True)

        st.write("")
        st.markdown('<p class="small">The model looks at all 12 inputs together. '
                    'From our data, the strongest churn signals are a complaint and '
                    'non-active status.</p>', unsafe_allow_html=True)
