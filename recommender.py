"""Helper functions used by the Streamlit app (kept separate so they can be tested)."""
import json
import pandas as pd

NUM = ["gwa", "math_grade", "science_grade", "english_grade",
       "riasec_r", "riasec_i", "riasec_a", "riasec_s", "riasec_e", "riasec_c"]
CAT = ["shs_strand"]
FEATURES = CAT + NUM
RIASEC_KEYS = ["R", "I", "A", "S", "E", "C"]
RIASEC_NAMES = {"R": "Realistic (hands-on)", "I": "Investigative (analytical)", "A": "Artistic (creative)",
                "S": "Social (helping)", "E": "Enterprising (leading)", "C": "Conventional (organizing)"}
FEATURE_LABELS = {"shs_strand": "SHS strand", "gwa": "general weighted average", "math_grade": "Math grade",
                  "science_grade": "Science grade", "english_grade": "English grade",
                  "riasec_r": "hands-on interest", "riasec_i": "analytical interest", "riasec_a": "creative interest",
                  "riasec_s": "helping interest", "riasec_e": "leading interest", "riasec_c": "organizing interest"}

# 3 statements per interest type (shown mixed together in the quiz)
QUIZ = {
 "R": ["I enjoy building, repairing, or working with tools or machines.",
       "I like working outdoors or with plants and animals.",
       "I prefer hands-on tasks over reading long texts."],
 "I": ["I enjoy solving puzzles and analyzing problems.",
       "I am curious about how science and nature work.",
       "I like doing experiments or researching answers."],
 "A": ["I enjoy drawing, designing, or creating media.",
       "I like writing stories, making music, or editing videos.",
       "I prefer work where I can be original and creative."],
 "S": ["I enjoy helping and teaching other people.",
       "People often come to me to talk about their problems.",
       "I like working in teams and caring for others."],
 "E": ["I enjoy leading groups and making decisions.",
       "I like selling ideas or persuading people.",
       "I would like to start my own business someday."],
 "C": ["I like organizing records, files, and schedules.",
       "I am careful with details and numbers.",
       "I prefer clear rules and step-by-step tasks."],
}

REGION_ORDER = ["National Capital Region (NCR)", "Cordillera Administrative Region (CAR)", "Region I (Ilocos Region)",
                "Region III (Central Luzon)", "Region IV-A (CALABARZON)", "Region IV-B (MIMAROPA)", "Region V (Bicol Region)",
                "Region VI (Western Visayas)", "Negros Island Region (NIR)", "Region VII (Central Visayas)",
                "Region VIII (Eastern Visayas)", "Region IX (Zamboanga Peninsula)", "Region X (Northern Mindanao)",
                "Region XI (Davao Region)", "Region XIII (Caraga)"]

def sort_regions(regions):
    return sorted(regions, key=lambda x: (REGION_ORDER.index(x) if x in REGION_ORDER else 99, x))

def quiz_items():
    """Interleave the types so similar statements are not grouped together."""
    return [(k, QUIZ[k][i]) for i in range(3) for k in RIASEC_KEYS]

def riasec_scores(answers):
    """answers: dict like {"R": [3,4,2], ...} -> dict of averages (1 to 5)."""
    return {k: round(sum(v) / len(v), 2) for k, v in answers.items()}

def build_row(strand, gwa, math, science, english, scores):
    row = {"shs_strand": strand, "gwa": gwa, "math_grade": math, "science_grade": science,
           "english_grade": english}
    for k in RIASEC_KEYS:
        row["riasec_" + k.lower()] = scores[k]
    return pd.DataFrame([row])[FEATURES]

def top_k(model, row, k=3):
    proba = model.predict_proba(row)[0]
    order = proba.argsort()[::-1][:k]
    return [(str(model.classes_[i]), float(proba[i])) for i in order]

def filter_schools(schools, group, scope, province, school_type, max_tuition):
    """scope: "Mindoro" or "Outside Mindoro". province: "Anywhere in Mindoro", "Oriental Mindoro" or "Occidental Mindoro"."""
    df = schools[(schools["program_group"] == group) & (schools["area"] == scope)].copy()
    if scope == "Mindoro" and province in ("Oriental Mindoro", "Occidental Mindoro"):
        df = df[df["province"] == province]
    if school_type == "Public (SUC/LUC)":
        df = df[df["school_type"].str.startswith(("SUC", "LUC", "Local"))]
    elif school_type == "Private":
        df = df[df["school_type"] == "Private"]
    t = pd.to_numeric(df["tuition_min"], errors="coerce")   # show a school if its lowest listed tuition fits
    df = df[(t <= max_tuition) | t.isna()]
    df = df.assign(_t=pd.to_numeric(df["tuition_min"], errors="coerce")).sort_values(["_t", "school_name"], na_position="last")
    return df.drop(columns="_t")

def explain(importance_path, scores, strand):
    """Short plain-language notes: what the model relies on, and the student's top interests."""
    notes = []
    try:
        with open(importance_path) as f:
            imp = json.load(f)
        top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:3]
        names = [FEATURE_LABELS.get(k, k) for k, _ in top]
        notes.append("Across all students in the training data, the model relies most on: " + ", ".join(names) + ".")
    except (FileNotFoundError, ValueError):
        pass
    best = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
    notes.append("Your strongest interest types in the quiz: " + " and ".join(RIASEC_NAMES[k] for k, _ in best) + ".")
    notes.append(f"Your SHS strand ({strand}) is also taken into account.")
    return notes
