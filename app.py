from flask import Flask, render_template, request
import re
import spacy
import PyPDF2
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ---------- Config ----------
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"pdf"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------- Load NLP model ----------
# Make sure you've run: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# ---------- Skills list (extend as needed) ----------
SKILLS = [
    "Python","C++","Java","Excel","SQL","Project Management","Data Analysis",
    "Machine Learning","Communication","Teamwork","Django","Flask","AWS"
]

# ---------- Helpers ----------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            try:
                text += (page.extract_text() or "") + "\n"
            except Exception:
                # If a page fails, continue gracefully
                continue
    return text

def extract_email(text):
    # Fixed: escaped dot before domain
    match = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    return match[0] if match else None

def extract_phone(text):
    # Simple international-ish matcher; adjust to your locale as needed
    match = re.findall(r"(?:(?:\+?\d{1,3}[\s\-\.]?)?(?:\(?\d{2,4}\)?[\s\-\.]?)\d{3,4}[\s\-\.]?\d{3,4})", text)
    # Filter obviously short matches
    match = [m.strip() for m in match if len(re.sub(r"\D", "", m)) >= 10]
    return match[0] if match else None

def _header_lines(text, n=15):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[:n]

def _is_probable_name(s):
    # Looks like "First Last" or "First M Last" etc.
    if len(s.split()) > 4 or len(s.split()) < 1:
        return False
    if any(ch.isdigit() for ch in s):
        return False
    # High title-case ratio
    tokens = s.split()
    cap_tokens = sum(1 for t in tokens if t[:1].isupper())
    return cap_tokens / max(1, len(tokens)) >= 0.75

def extract_name(text):
    # Strategy:
    # 1) Look at top-of-document lines for a clean, title-cased name line
    # 2) Use spaCy PERSON entities from the header area
    # 3) Fallback to email prefix (e.g., john.doe@ -> John Doe)
    blacklist = set([s.lower() for s in SKILLS] + ["curriculum", "vitae", "resume", "objective", "summary", "profile"])

    header = "\n".join(_header_lines(text, n=20))
    header_lines = _header_lines(text, n=8)

    # (1) Regex/heuristic from header lines
    name_line_regex = re.compile(r"^[A-Z][a-zA-Z\-']+(?:\s[A-Z][a-zA-Z\-']+){0,2}$")
    for ln in header_lines:
        lcl = ln.lower()
        if any(k in lcl for k in ["email", "phone", "mobile", "linkedin", "github", "@"]):
            continue
        if name_line_regex.match(ln) and _is_probable_name(ln):
            toks = [t for t in ln.split() if t.lower() not in blacklist]
            if toks:
                return " ".join(toks)

    # (2) spaCy NER on header area
    doc = nlp(header)
    cand_ents = []
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            name = ent.text.strip()
            if not name:
                continue
            toks = [t for t in name.split() if t.lower() not in blacklist]
            # avoid single-token common words
            if not toks:
                continue
            if _is_probable_name(" ".join(toks)):
                cand_ents.append(" ".join(toks))

    if cand_ents:
        # Prefer the earliest mention in header
        return cand_ents[0]

    # (3) Fallback: email prefix
    email = extract_email(text)
    if email:
        prefix = email.split("@")[0]
        parts = re.split(r"[._\-]+", prefix)
        parts = [p for p in parts if p and p.lower() not in {"mail", "email", "contact", "me"}]
        if parts:
            guess = " ".join(p.capitalize() for p in parts[:2])
            if _is_probable_name(guess):
                return guess

    return None

def extract_skills(text):
    found = []
    for skill in SKILLS:
        pattern = re.compile(r"\b" + re.escape(skill) + r"\b", re.I)
        if re.search(pattern, text):
            found.append(skill)
    return sorted(list(set(found)))

SECTION_KEYWORDS = {
    "education": ["education", "academics"],
    "experience": ["experience", "work experience", "professional experience"],
    "projects": ["projects", "personal projects"],
    "skills": ["skills", "technical skills"],
    "summary": ["summary", "objective", "profile"],
    "certifications": ["certifications", "licenses"]
}

def has_section(text, key):
    ltext = text.lower()
    return any(kw in ltext for kw in SECTION_KEYWORDS.get(key, []))

def score_resume(text, parsed):
    # Simple heuristic scoring out of 100 with breakdown
    score = 0
    breakdown = {}

    # Contact (25)
    contact = 0
    if parsed.get("Name"): contact += 7
    if parsed.get("Email"): contact += 9
    if parsed.get("Phone"): contact += 9
    breakdown["Contact info"] = contact
    score += contact

    # Sections (30)
    secs = 0
    secs += 12 if has_section(text, "experience") else 0
    secs += 8 if has_section(text, "education") else 0
    secs += 5 if has_section(text, "skills") else 0
    secs += 3 if has_section(text, "projects") else 0
    secs += 2 if has_section(text, "summary") else 0
    breakdown["Key sections"] = secs
    score += secs

    # Skills match (25)
    skills_found = parsed.get("Skills", [])
    coverage = len(skills_found) / max(1, len(SKILLS))
    skills_points = round(25 * min(1.0, coverage))
    breakdown["Skills match"] = skills_points
    score += skills_points

    # Links (5)
    links_points = 0
    if re.search(r"linkedin\.com", text, re.I):
        links_points += 3
    if re.search(r"github\.com", text, re.I):
        links_points += 2
    breakdown["Links"] = links_points
    score += links_points

    # Length heuristic (15) — ideal 300–900 words
    words = re.findall(r"\w+", text)
    wc = len(words)
    length_points = 0
    if 300 <= wc <= 900:
        length_points = 15
    elif 200 <= wc < 300 or 900 < wc <= 1200:
        length_points = 8
    else:
        length_points = 3
    breakdown["Length/conciseness"] = length_points
    score += length_points

    score = min(100, score)

    # Suggestions
    suggestions = []
    if not parsed.get("Name"):
        suggestions.append("Add a clear full name at the top (e.g., 'First Last').")
    if not parsed.get("Email"):
        suggestions.append("Include a professional email address.")
    if not parsed.get("Phone"):
        suggestions.append("Add a reachable phone number with country/area code.")
    for key, label in [("experience", "Work Experience"), ("education", "Education"), ("skills", "Skills")]:
        if not has_section(text, key):
            suggestions.append(f"Add a prominent '{label}' section.")
    if not re.search(r"linkedin\.com", text, re.I):
        suggestions.append("Add a LinkedIn profile link.")
    if wc < 300:
        suggestions.append("Add more detail: responsibilities, achievements, and outcomes.")
    if wc > 900:
        suggestions.append("Reduce length: keep it concise and focused on impacts.")

    return {"total": score, "breakdown": breakdown, "suggestions": suggestions}

# ---------- Flask routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    data = None
    score = None
    error = None
    if request.method == "POST":
        if "resume" not in request.files:
            error = "No file uploaded."
            return render_template("index.html", data=data, score=score, error=error)

        file = request.files["resume"]
        if file.filename == "":
            error = "No file selected."
            return render_template("index.html", data=data, score=score, error=error)

        if not allowed_file(file.filename):
            error = "Only PDF files are supported."
            return render_template("index.html", data=data, score=score, error=error)

        filename = secure_filename(file.filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)

        text = extract_text_from_pdf(path)
        data = {
            "Name": extract_name(text),
            "Email": extract_email(text),
            "Phone": extract_phone(text),
            "Skills": extract_skills(text)
        }
        score = score_resume(text, data)

    return render_template("index.html", data=data, score=score, error=error)

if __name__ == "__main__":
    # For local dev
    app.run(debug=True)