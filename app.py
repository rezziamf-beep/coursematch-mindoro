import os
import joblib
import pandas as pd
import streamlit as st
from recommender import (RIASEC_KEYS, quiz_items, riasec_scores, build_row, top_k, filter_schools, explain)

GREEN, BROWN, BEIGE, WHITE = "#C1A3A5", "#AF737F", "#DDDDDD", "#EDE6D4",
MODEL_FILE, SCHOOL_FILE, IMPORTANCE_FILE = "course_model.joblib", "schools.csv", "feature_importance.json"

st.set_page_config(page_title="CourseMatch Mindoro", page_icon="🎓", layout="centered")

st.markdown(f"""
<style>
.stApp {{ background-color: {BEIGE}; color: {GREEN}; }}
.block-container {{ padding-top: 1.4rem; max-width: 720px; }}
.hero {{ background: {GREEN}; color: {WHITE}; padding: 22px 24px; border-radius: 18px;
        border-bottom: 6px solid {BROWN}; margin-bottom: 14px; }}
.hero h1 {{ color: {WHITE}; font-size: 1.7rem; margin: 0 0 4px 0; padding: 0; }}
.hero p {{ color: {BEIGE}; margin: 0; font-size: 0.95rem; }}
div[data-testid="stForm"] {{ background: {WHITE}; border: none; border-radius: 16px; padding: 18px; }}
.rec {{ background: {WHITE}; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; border-left: 8px solid {BROWN}; }}
.rec .name {{ font-weight: 700; color: {GREEN}; font-size: 1.05rem; }}
.rec .rank {{ color: {BROWN}; font-weight: 700; margin-right: 6px; }}
.bar {{ background: #E6E6DA; border-radius: 8px; height: 12px; margin-top: 8px; }}
.bar > div {{ background: {BROWN}; height: 12px; border-radius: 8px; }}
.pct {{ float: right; color: {GREEN}; font-weight: 700; }}
.stButton > button, .stFormSubmitButton > button {{ background-color: {BROWN}; color: {WHITE}; border: none; border-radius: 10px; font-weight: 600; }}
.stButton > button:hover, .stFormSubmitButton > button:hover {{ background-color: {GREEN}; color: {WHITE}; }}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='hero'><h1>🎓 CourseMatch Mindoro</h1>"
            "<p>Find college program groups that fit you, and schools in Oriental and Occidental Mindoro that offer them</p></div>",
            unsafe_allow_html=True)

# ---------- Load model and school list ----------
if not (os.path.exists(MODEL_FILE) and os.path.exists(SCHOOL_FILE)):
    st.error("Missing files. Run `python train.py` first, and make sure `schools.csv` is in this folder.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_schools():
    return pd.read_csv(SCHOOL_FILE)


model, schools = load_model(), load_schools()

# ---------- Step handling ----------
ss = st.session_state
ss.setdefault("step", 1)
STEPS = ["Profile", "Interests", "Preferences", "Results"]


def go(n):
    ss["step"] = n
    st.rerun()


st.progress(ss["step"] / 4, text=f"Step {ss['step']} of 4: {STEPS[ss['step'] - 1]}")

# ---------- Step 1: profile ----------
if ss["step"] == 1:
    p = ss.get("profile", {})
    strands = ["STEM", "ABM", "HUMSS", "GAS", "TVL", "Other"]
    with st.form("profile_form"):
        st.subheader("Your senior high school record")
        strand = st.selectbox("SHS strand", strands, index=strands.index(p.get("strand", "STEM")))
        gwa = st.number_input("General weighted average (60 to 100)", 60.0, 100.0, float(p.get("gwa", 85.0)), 0.1)
        math = st.number_input("Math grade (60 to 100)", 60.0, 100.0, float(p.get("math", 85.0)), 0.1)
        sci = st.number_input("Science grade (60 to 100)", 60.0, 100.0, float(p.get("sci", 85.0)), 0.1)
        eng = st.number_input("English grade (60 to 100)", 60.0, 100.0, float(p.get("eng", 85.0)), 0.1)
        if st.form_submit_button("Next: interest quiz ▶", use_container_width=True):
            ss["profile"] = dict(strand=strand, gwa=gwa, math=math, sci=sci, eng=eng)
            go(2)

# ---------- Step 2: interest quiz ----------
elif ss["step"] == 2:
    saved = ss.get("quiz", {})
    with st.form("quiz_form"):
        st.subheader("Interest quiz")
        st.caption("Rate each statement: 1 = not at all, 5 = very much. There are no right or wrong answers.")
        answers = {}
        for i, (key, text) in enumerate(quiz_items()):
            answers[i] = st.radio(f"{i + 1}. {text}", [1, 2, 3, 4, 5], index=saved.get(i, 3) - 1,
                                  horizontal=True, key=f"q{i}")
        if st.form_submit_button("Next: preferences ▶", use_container_width=True):
            ss["quiz"] = answers
            go(3)
    if st.button("◀ Back"):
        go(1)

# ---------- Step 3: preferences ----------
elif ss["step"] == 3:
    pref = ss.get("pref", {})
    provinces = ["Anywhere in Mindoro", "Oriental Mindoro", "Occidental Mindoro"]
    types = ["Any", "Public (SUC/LUC)", "Private"]
    with st.form("pref_form"):
        st.subheader("School preferences")
        st.caption("These only filter the school list. They are not used by the prediction model.")
        province = st.selectbox("Where in Mindoro?", provinces, index=provinces.index(pref.get("province", provinces[0])))
        stype = st.radio("School type", types, index=types.index(pref.get("stype", "Any")), horizontal=True)
        tuition = st.slider("Maximum tuition per semester (₱)", 0, 150000, int(pref.get("tuition", 40000)), 1000)
        outside = st.checkbox("Also show options outside Mindoro", value=pref.get("outside", True))
        if st.form_submit_button("Get recommendations ▶", use_container_width=True):
            ss["pref"] = dict(province=province, stype=stype, tuition=tuition, outside=outside)
            go(4)
    if st.button("◀ Back"):
        go(2)

# ---------- Step 4: results ----------
else:
    p, pref, quiz = ss["profile"], ss["pref"], ss["quiz"]
    grouped = {k: [] for k in RIASEC_KEYS}
    for i, (key, _) in enumerate(quiz_items()):
        grouped[key].append(quiz[i])
    scores = riasec_scores(grouped)
    row = build_row(p["strand"], p["gwa"], p["math"], p["sci"], p["eng"], scores)
    results = top_k(model, row, 3)

    st.subheader("Your top 3 program group matches")
    for rank, (group, prob) in enumerate(results, 1):
        st.markdown(
            f"<div class='rec'><span class='pct'>{prob:.0%}</span>"
            f"<span class='rank'>{rank}.</span><span class='name'>{group}</span>"
            f"<div class='bar'><div style='width:{max(prob * 100, 2):.0f}%'></div></div></div>",
            unsafe_allow_html=True)
    st.caption("Percentages show how strongly the model matches your profile to each program group. "
               "They are not chances of success or admission.")

    st.subheader("Schools offering these programs")
    tabs = st.tabs([g.split(",")[0].split(" and ")[0] for g, _ in results])
    for tab, (group, _) in zip(tabs, results):
        with tab:
            st.markdown(f"**{group}**")
            local = filter_schools(schools, group, "Mindoro", pref["province"], pref["stype"], pref["tuition"])
            if local.empty:
                st.info("No school in the Mindoro list matches these filters yet. "
                        "Try 'Anywhere in Mindoro', 'Any' school type, or a higher tuition limit"
                        + (", or see the options outside Mindoro below." if pref["outside"] else "."))
            else:
                st.markdown("**In Mindoro**")
                st.dataframe(local[["school_name", "city", "province", "school_type", "program_name", "tuition_note", "website"]],
                             hide_index=True, use_container_width=True, column_config={
                                 "school_name": "School", "city": "Campus / town", "province": "Province", "school_type": "Type",
                                 "program_name": "Programs", "tuition_note": "Estimated tuition / sem",
                                 "website": st.column_config.LinkColumn("Website")})
            if pref["outside"]:
                away = filter_schools(schools, group, "Outside Mindoro", "", pref["stype"], pref["tuition"])
                with st.expander(f"Outside Mindoro ({len(away)} options)", expanded=local.empty and not away.empty):
                    if away.empty:
                        st.write("No outside options match these filters.")
                    else:
                        st.dataframe(away[["school_name", "city", "region", "school_type", "program_name", "tuition_note", "website"]],
                                     hide_index=True, use_container_width=True, column_config={
                                         "school_name": "School", "city": "City", "region": "Region", "school_type": "Type",
                                         "program_name": "Programs", "tuition_note": "Estimated tuition / sem",
                                         "website": st.column_config.LinkColumn("Website")})
    st.caption("Tuition figures are estimates and can change. Free tuition in state and local universities applies only to "
               "eligible students. Always confirm programs, fees, and requirements with the school.")

    with st.expander("Why these results?"):
        for note in explain(IMPORTANCE_FILE, scores, p["strand"]):
            st.write("• " + note)

    st.info("CourseMatch Mindoro gives suggestions based on patterns in survey data. It does not guarantee admission "
            "or success. Please talk with your guidance counselor and check each school's requirements.")
    c1, c2 = st.columns(2)
    if c1.button("◀ Edit preferences", use_container_width=True):
        go(3)
    if c2.button("Start over", use_container_width=True):
        for k in ["profile", "quiz", "pref"] + [f"q{i}" for i in range(18)]:
            ss.pop(k, None)
        go(1)
