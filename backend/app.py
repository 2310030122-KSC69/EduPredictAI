"""EduPredict Enhanced - app.py"""
import os
import re
import csv
import io
import json
import uuid
import hashlib
import random
import subprocess
import logging
import numpy as np
from datetime import datetime, date, timedelta
from flask import Flask, request, jsonify, render_template, session, redirect
import joblib
import hmac
from werkzeug.security import generate_password_hash, check_password_hash
from flask_wtf.csrf import CSRFProtect, CSRFError
# ── Input sanitizer ──────────────────────────────────────────────────────────
def clean_input(val):
    if isinstance(val, str):
        return " ".join(val.strip().split())
    return val

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR   = os.path.join(BASE_DIR, "..", "models")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
DATA_DIR = os.path.join("/tmp", "edupredictai_data")
os.makedirs(DATA_DIR, exist_ok=True)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=os.path.join(FRONTEND_DIR, "templates"),
    static_folder=os.path.join(FRONTEND_DIR, "static"),
)
app.config["SECRET_KEY"] = os.environ["FLASK_SECRET_KEY"]
# Session security
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "").lower() == "true",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)

# CSRF protection
csrf = CSRFProtect(app)

@app.errorhandler(CSRFError)
def handle_csrf_error(e):
    return jsonify({"error": "CSRF validation failed. Refresh the page and try again."}), 400
# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(BASE_DIR, "app.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)
logger.info("EduPredict server starting up...")

# ── ML Artifacts ──────────────────────────────────────────────────────────────
def load_artifacts():
    logger.info("Loading ML models...")
    a = {}
    for n in ["rf_model", "gb_model", "lr_model", "svm_model", "scaler", "label_encoder"]:
        p = os.path.join(MODELS_DIR, f"{n}.pkl")
        if os.path.exists(p):
            a[n] = joblib.load(p)
            logger.info(f"Loaded {n}")
        else:
            logger.warning(f"Model {n} not found at {p}")
    mp = os.path.join(MODELS_DIR, "metadata.json")
    if os.path.exists(mp):
        with open(mp) as f:
            a["metadata"] = json.load(f)
    return a

ARTIFACTS    = load_artifacts()
MODEL_MAP    = {"random_forest": "rf_model", "gradient_boosting": "gb_model",
                "logistic_regression": "lr_model", "svm": "svm_model"}
FEATURE_COLS = ["study_hours_per_day", "attendance_rate", "previous_gpa",
                "assignments_completed", "sleep_hours", "extracurricular_activities",
                "parental_education", "internet_access", "tutoring_sessions",
                "stress_level", "motivation_score", "part_time_job"]
SUBJECTS_MAP = {
    "B.Tech CS":  ["Data Structures", "Algorithms", "DBMS", "OS", "CN", "ML"],
    "B.Tech ECE": ["Signals", "Electronics", "Communication", "VLSI", "Embedded"],
    "B.Tech ME":  ["Thermodynamics", "Fluid Mechanics", "Manufacturing", "Design"],
}

# ── Quiz Bank ─────────────────────────────────────────────────────────────────
QUIZ_BANK = {
    "Data Structures": [
        {"q": "Time complexity of binary search?",                          "opts": ["O(n)", "O(log n)", "O(n²)", "O(1)"],                                                              "ans": 1, "exp": "Binary search halves the search space each step → O(log n)"},
        {"q": "Which data structure uses LIFO order?",                      "opts": ["Queue", "Stack", "Heap", "Tree"],                                                                  "ans": 1, "exp": "Stack = Last In, First Out"},
        {"q": "Which traversal gives sorted output for BST?",               "opts": ["Pre-order", "Post-order", "In-order", "Level-order"],                                              "ans": 2, "exp": "In-order (Left→Root→Right) gives sorted output for a BST"},
        {"q": "Array vs Linked List: random access is O(1) in?",            "opts": ["Linked List", "Both", "Array", "Neither"],                                                         "ans": 2, "exp": "Array supports O(1) random access via index; linked list needs O(n) traversal"},
        {"q": "Worst case of QuickSort?",                                   "opts": ["O(n log n)", "O(n)", "O(n²)", "O(log n)"],                                                         "ans": 2, "exp": "QuickSort worst case O(n²) when pivot is always min/max element"},
        {"q": "Data structure used for BFS?",                               "opts": ["Stack", "Priority Queue", "Queue", "Array"],                                                       "ans": 2, "exp": "BFS uses a Queue (FIFO) to explore nodes level by level"},
        {"q": "Height of balanced BST with n nodes?",                       "opts": ["O(n)", "O(n²)", "O(log n)", "O(1)"],                                                              "ans": 2, "exp": "Balanced BST maintains O(log n) height"},
    ],
    "Algorithms": [
        {"q": "Merge Sort uses which technique?",                           "opts": ["Greedy", "Dynamic Programming", "Divide and Conquer", "Backtracking"],                             "ans": 2, "exp": "Merge Sort divides, sorts halves, then merges — classic Divide & Conquer"},
        {"q": "Dijkstra's algorithm finds?",                                "opts": ["MST", "Shortest path", "Topological order", "Cycles"],                                             "ans": 1, "exp": "Dijkstra finds shortest path from source to all vertices in weighted graph"},
        {"q": "Best case of Bubble Sort?",                                  "opts": ["O(n²)", "O(n log n)", "O(n)", "O(1)"],                                                             "ans": 2, "exp": "Optimized Bubble Sort is O(n) when array is already sorted"},
        {"q": "Floyd-Warshall uses which approach?",                        "opts": ["Greedy", "Divide & Conquer", "Dynamic Programming", "Backtracking"],                              "ans": 2, "exp": "Floyd-Warshall uses dynamic programming to find all-pairs shortest paths"},
    ],
    "DBMS": [
        {"q": "ACID stands for?",                                           "opts": ["Atomicity Consistency Isolation Durability", "Array Cursor Index Data", "Auto Commit Insert Delete", "None"], "ans": 0, "exp": "ACID ensures reliable transaction processing in databases"},
        {"q": "Which normal form removes partial dependencies?",            "opts": ["1NF", "2NF", "3NF", "BCNF"],                                                                      "ans": 1, "exp": "2NF removes partial dependencies on composite primary keys"},
        {"q": "SQL command to permanently remove a table?",                 "opts": ["DELETE", "TRUNCATE", "DROP", "REMOVE"],                                                            "ans": 2, "exp": "DROP TABLE removes the table structure; DELETE removes only rows"},
        {"q": "Which JOIN returns all rows from both tables?",              "opts": ["INNER JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"],                                        "ans": 3, "exp": "FULL OUTER JOIN returns all rows; missing matches get NULL values"},
        {"q": "An index in a database is?",                                 "opts": ["Stored procedure", "Fast lookup data structure", "A constraint", "A view"],                        "ans": 1, "exp": "Index improves data retrieval speed at cost of storage and write speed"},
    ],
    "OS": [
        {"q": "Which scheduling minimizes average waiting time?",           "opts": ["FCFS", "SJF", "Round Robin", "Priority"],                                                          "ans": 1, "exp": "SJF (Shortest Job First) provably minimizes average waiting time"},
        {"q": "Deadlock requires which four conditions?",                   "opts": ["Only mutual exclusion", "Mutual excl, Hold&Wait, No preemption, Circular wait", "Only circular wait", "None"], "ans": 1, "exp": "All four Coffman conditions must hold simultaneously for deadlock"},
        {"q": "Virtual memory allows?",                                     "opts": ["Faster CPU", "Programs larger than RAM", "Parallel execution", "Disk compression"],               "ans": 1, "exp": "Virtual memory uses disk as extended RAM for larger program execution"},
        {"q": "Thrashing is caused by?",                                    "opts": ["CPU overheating", "Excessive paging", "Hard disk failure", "Cache miss"],                         "ans": 1, "exp": "Thrashing: system spends more time swapping pages than executing"},
    ],
    "CN": [
        {"q": "IP operates at which OSI layer?",                            "opts": ["Application", "Transport", "Network", "Data Link"],                                                "ans": 2, "exp": "IP (Internet Protocol) works at Layer 3 — the Network layer"},
        {"q": "Which protocol guarantees delivery?",                        "opts": ["UDP", "Both", "TCP", "Neither"],                                                                   "ans": 2, "exp": "TCP is connection-oriented with acknowledgment, retransmission, and ordering"},
        {"q": "IPv4 address size?",                                         "opts": ["16 bits", "32 bits", "64 bits", "128 bits"],                                                       "ans": 1, "exp": "IPv4 = 32 bits (4 octets), IPv6 = 128 bits"},
        {"q": "HTTPS uses which port?",                                     "opts": ["80", "21", "443", "22"],                                                                           "ans": 2, "exp": "HTTPS=443, HTTP=80, FTP=21, SSH=22"},
    ],
    "ML": [
        {"q": "Overfitting means?",                                         "opts": ["Model too simple", "Memorizes training data", "High accuracy always", "Model is fast"],            "ans": 1, "exp": "Overfitting: model learns noise in training data, fails to generalize"},
        {"q": "Gradient Descent minimizes?",                                "opts": ["Data size", "Loss function", "Model complexity", "Feature count"],                                 "ans": 1, "exp": "Gradient Descent iteratively adjusts weights to minimize the loss function"},
        {"q": "Random Forest is an ensemble of?",                           "opts": ["Neural Networks", "SVMs", "Decision Trees", "K-NN"],                                              "ans": 2, "exp": "Random Forest aggregates predictions from multiple decision trees"},
        {"q": "Kernel trick in SVM?",                                       "opts": ["Data compression", "Maps to higher dimensions", "Reduces features", "Speeds training"],           "ans": 1, "exp": "Kernel trick implicitly maps data to higher-dimensional space for non-linear classification"},
        {"q": "Cross-validation is used for?",                              "opts": ["Feature selection", "Model evaluation", "Data cleaning", "Training speed"],                       "ans": 1, "exp": "Cross-validation estimates model performance by rotating train/test splits"},
    ],
    "General": [
        {"q": "CPU stands for?",                                            "opts": ["Central Processing Unit", "Computer Processing Unit", "Core Parallel Unit", "None"],              "ans": 0, "exp": "CPU = Central Processing Unit — primary component executing program instructions"},
        {"q": "What is RAM?",                                               "opts": ["Read Access Memory", "Random Access Memory", "Rapid Array Memory", "None"],                       "ans": 1, "exp": "RAM = Random Access Memory — volatile primary memory for active processes"},
        {"q": "Git is used for?",                                           "opts": ["Database management", "Version control", "Web hosting", "Monitoring"],                            "ans": 1, "exp": "Git is a distributed version control system for tracking code changes"},
        {"q": "HTTP stands for?",                                           "opts": ["HyperText Transfer Protocol", "High Transfer Text Protocol", "HyperText Terminal Protocol", "None"], "ans": 0, "exp": "HTTP = HyperText Transfer Protocol — foundation of web communication"},
        {"q": "Which language styles web pages?",                           "opts": ["JavaScript", "HTML", "CSS", "Python"],                                                             "ans": 2, "exp": "CSS (Cascading Style Sheets) controls visual presentation of HTML content"},
    ],
    "Signals": [
        {"q": "Nyquist sampling rate must be at least?",                    "opts": ["Equal to max frequency", "Twice the max frequency", "Half the max frequency", "Four times max frequency"], "ans": 1, "exp": "Nyquist theorem requires fs >= 2 * fmax to reconstruct a band-limited signal without aliasing"},
        {"q": "Fourier Transform converts a signal from?",                  "opts": ["Frequency to time domain", "Time to frequency domain", "Digital to analog", "Phase to amplitude"],     "ans": 1, "exp": "Fourier Transform decomposes a time-domain signal into its frequency components"},
        {"q": "A system is LTI if it satisfies?",                           "opts": ["Causality and stability", "Linearity and time invariance", "Periodicity and symmetry", "Passivity"],     "ans": 1, "exp": "LTI stands for Linear and Time-Invariant"},
    ],
    "Electronics": [
        {"q": "A BJT is primarily a?",                                      "opts": ["Voltage-controlled device", "Current-controlled device", "Optical device", "Passive resistor"],      "ans": 1, "exp": "Bipolar Junction Transistors control collector current via base current"},
        {"q": "Ideal op-amp input impedance is?",                           "opts": ["Zero", "100 Ohms", "Infinite", "1 Megaohm"],                                                           "ans": 2, "exp": "An ideal operational amplifier draws zero input current due to infinite input impedance"},
        {"q": "Zener diode in reverse bias is used for?",                   "opts": ["Amplification", "Voltage regulation", "Oscillation", "Rectification"],                                 "ans": 1, "exp": "Zener diodes maintain a stable breakdown voltage in reverse bias"},
    ],
    "Communication": [
        {"q": "Shannon-Hartley theorem relates channel capacity to?",       "opts": ["Bandwidth and SNR", "Carrier frequency only", "Antenna height", "Cable length"],                       "ans": 0, "exp": "C = B * log2(1 + SNR) links bandwidth and signal-to-noise ratio to capacity"},
        {"q": "In AM, overmodulation occurs when modulation index is?",     "opts": ["Less than 0.5", "Equal to 0.5", "Equal to 1", "Greater than 1"],                                       "ans": 3, "exp": "Modulation index > 1 distorts the envelope in Amplitude Modulation"},
        {"q": "PSK stands for?",                                            "opts": ["Pulse Shift Keying", "Phase Shift Keying", "Packet Signal Key", "Power Spectrum Key"],             "ans": 1, "exp": "Phase Shift Keying encodes data by changing the phase of a carrier wave"},
    ],
    "VLSI": [
        {"q": "CMOS inverter uses which pair of transistors?",              "opts": ["Two NMOS", "Two PMOS", "PMOS and NMOS", "Two BJTs"],                                                   "ans": 2, "exp": "Complementary MOS pairs a pull-up PMOS with a pull-down NMOS"},
        {"q": "Static power dissipation in CMOS is primarily due to?",      "opts": ["Switching capacitance", "Leakage current", "Short-circuit current", "Clock skew"],                      "ans": 1, "exp": "Subthreshold and gate leakage currents dominate static CMOS power"},
    ],
    "Embedded": [
        {"q": "Which protocol uses SDA and SCL lines?",                     "opts": ["SPI", "UART", "I2C", "CAN"],                                                                           "ans": 2, "exp": "I2C communicates over two bidirectional lines: SDA (data) and SCL (clock)"},
        {"q": "Watchdog timer in microcontrollers prevents?",               "opts": ["Clock drift", "System hangs/infinite loops", "Voltage ripple", "Memory fragmentation"],                "ans": 1, "exp": "A watchdog resets the MCU if firmware fails to refresh it within a timeout"},
    ],
    "Thermodynamics": [
        {"q": "First law of thermodynamics expresses conservation of?",       "opts": ["Momentum", "Mass", "Energy", "Entropy"],                                                               "ans": 2, "exp": "The First Law states that energy is conserved across heat and work transfers"},
        {"q": "Maximum theoretical efficiency of a heat engine is given by?", "opts": ["Otto cycle", "Rankine cycle", "Carnot cycle", "Diesel cycle"],                                         "ans": 2, "exp": "Carnot efficiency (1 - Tc/Th) defines the reversible upper limit"},
        {"q": "Entropy of an isolated system during an irreversible process?", "opts": ["Decreases", "Remains zero", "Increases", "Oscillates"],                                                  "ans": 2, "exp": "By the Second Law, total entropy increases in irreversible processes"},
    ],
    "Fluid Mechanics": [
        {"q": "Reynolds number is the ratio of?",                           "opts": ["Viscous to gravity forces", "Inertial to viscous forces", "Pressure to surface tension", "Lift to drag"], "ans": 1, "exp": "Re = rho*v*L / mu compares inertial forces to viscous forces"},
        {"q": "Bernoulli's equation assumes the fluid is?",                 "opts": ["Compressible and viscous", "Inviscid and incompressible", "Turbulent only", "Non-Newtonian"],          "ans": 1, "exp": "Classical Bernoulli assumes steady, inviscid, incompressible flow along a streamline"},
    ],
    "Manufacturing": [
        {"q": "Which process uses a rotating multi-point cutter?",          "opts": ["Turning", "Milling", "Forging", "Extrusion"],                                                          "ans": 1, "exp": "Milling removes material using a rotating multi-tooth cutting tool"},
        {"q": "CNC stands for?",                                            "opts": ["Computer Numerical Control", "Central Node Controller", "Cycle Network Control", "None"],            "ans": 0, "exp": "Computer Numerical Control automates machine tool paths"},
    ],
    "Design": [
        {"q": "Factor of safety is defined as?",                            "opts": ["Working stress / Yield stress", "Ultimate or Yield strength / Working stress", "Strain / Stress", "Load * Area"], "ans": 1, "exp": "Factor of safety = material strength / allowable design stress"},
        {"q": "Von Mises criterion predicts failure for?",                  "opts": ["Brittle materials", "Ductile materials", "Fluids", "Composites only"],                                 "ans": 1, "exp": "Distortion energy (Von Mises) criterion accurately models ductile yielding"},
    ],
}

# ── DB helpers ────────────────────────────────────────────────────────────────
DB_FILE = os.path.join(DATA_DIR, "db.json")

def load_db():
    logger.info("Loading database...")
    if os.path.exists(DB_FILE):
        with open(DB_FILE) as f:
            logger.info("Database loaded from file")
            return json.load(f)
    logger.warning("Database file not found, initializing fresh database...")
    return init_db()

def save_db(db):
    try:
        with open(DB_FILE, "w") as f:
            json.dump(db, f, indent=2, default=str)
        logger.debug("Database saved successfully")
    except Exception as e:
        logger.error(f"Failed to save database: {e}")

def next_id(collection, prefix, width=4):
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_num = 0
    for key in collection.keys():
        m = pattern.match(str(key))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"{prefix}{str(max_num + 1).zfill(width)}"

def get_courses_map():
    courses = DB.setdefault("courses", {k: list(v) for k, v in SUBJECTS_MAP.items()})
    return courses

def get_course_subjects(course):
    courses = get_courses_map()
    if course in courses:
        return list(courses[course])
    return list(SUBJECTS_MAP.get(course, []))

def log_audit(action, target, details=""):
    u = current_user()
    entry = {
        "id": str(uuid.uuid4())[:8],
        "actor_id": session.get("user_id", "system"),
        "actor_name": u.get("name", "System") if u else "System",
        "actor_role": u.get("role", "system") if u else "system",
        "action": action,
        "target": target,
        "details": details,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ip": get_client_ip(),
    }
    logs = DB.setdefault("audit_logs", [])
    logs.insert(0, entry)
    if len(logs) > 300:
        del logs[300:]

MARK_LIMITS = {
    "insem1": 25,
    "insem_lab": 25,
    "insem2": 25,
    "end_sem": 50,
    "end_lab": 25,
}

def validate_marks_payload(b):
    if not isinstance(b, dict):
        return None, "Invalid request body"
    supplied_fields = set(b.keys()) - {"subject"}
    if not supplied_fields or not supplied_fields.issubset(MARK_LIMITS):
        return None, "Invalid or missing mark fields"
    validated = {}
    for field in supplied_fields:
        value = b[field]
        if isinstance(value, bool):
            return None, f"Invalid value for {field}"
        try:
            mark = int(value)
        except (ValueError, TypeError, OverflowError):
            return None, f"Invalid value for {field}"
        if str(mark) != str(value).strip() or not 0 <= mark <= MARK_LIMITS[field]:
            return None, f"{field} must be between 0 and {MARK_LIMITS[field]}"
        validated[field] = mark
    return validated, None

def normalize_mark_entry(m):
    if "mid1" in m and "insem1" not in m:
        return {
            "insem1": m.get("mid1", 0), "insem_lab": 0,
            "insem2": m.get("mid2", 0), "end_sem": m.get("final", 0),
            "end_lab": m.get("assignment", 0),
        }
    return {k: int(m.get(k, 0) or 0) for k in MARK_LIMITS}

def compute_student_snapshot(sid):
    student = DB.get("students", {}).get(sid, {})
    att = DB.get("attendance", {}).get(sid, {})
    marks = DB.get("marks", {}).get(sid, {})
    qa = DB.get("quiz_attempts", {}).get(sid, {})

    att_by_sub = {}
    att_rates = []
    for sub, d in att.items():
        tot = int(d.get("total", 0) or 0)
        pres = int(d.get("present", 0) or 0)
        rate = round(pres / tot * 100, 1) if tot > 0 else 0.0
        recs = d.get("records", [])
        recent_recs = recs[-10:]
        earlier_recs = recs[:-10] if len(recs) > 10 else []
        recent_rate = round(sum(1 for r in recent_recs if r.get("status") == "present") / len(recent_recs) * 100, 1) if recent_recs else rate
        earlier_rate = round(sum(1 for r in earlier_recs if r.get("status") == "present") / len(earlier_recs) * 100, 1) if earlier_recs else rate
        att_by_sub[sub] = {
            "present": pres, "total": tot, "rate": rate,
            "recent_rate": recent_rate, "delta": round(recent_rate - earlier_rate, 1),
        }
        if tot > 0:
            att_rates.append(rate)

    avg_att = round(sum(att_rates) / len(att_rates), 1) if att_rates else 0.0

    marks_by_sub = {}
    pcts = []
    stage_sums = {k: 0 for k in MARK_LIMITS}
    for sub, raw_m in marks.items():
        m = normalize_mark_entry(raw_m)
        total = compute_total(m)
        pct = round(total / compute_max() * 100, 1)
        marks_by_sub[sub] = {**m, "total": total, "max": compute_max(), "percentage": pct, "grade": get_grade(pct)}
        pcts.append(pct)
        for k in MARK_LIMITS:
            stage_sums[k] += m[k]

    n_subs = len(marks_by_sub)
    avg_pct = round(sum(pcts) / n_subs, 1) if n_subs else 0.0
    gpa = round(avg_pct / 25.0, 2)

    stage_trend = []
    if n_subs:
        stage_labels = [
            ("insem1", "InSem 1"), ("insem_lab", "InSem Lab"),
            ("insem2", "InSem 2"), ("end_sem", "End Sem"), ("end_lab", "End Lab"),
        ]
        for key, lbl in stage_labels:
            avg_stage_pct = round((stage_sums[key] / (n_subs * MARK_LIMITS[key])) * 100, 1)
            stage_trend.append({"stage": key, "label": lbl, "percentage": avg_stage_pct})
        insem1_pct = stage_trend[0]["percentage"]
        insem2_pct = stage_trend[2]["percentage"]
        internal_delta = round(insem2_pct - insem1_pct, 1)
    else:
        internal_delta = 0.0

    weak_subjects = []
    all_subs = sorted(set(list(att_by_sub.keys()) + list(marks_by_sub.keys())))
    sub_quiz = qa.get("subject_stats", {})
    for sub in all_subs:
        reasons = []
        m_info = marks_by_sub.get(sub)
        a_info = att_by_sub.get(sub)
        q_info = sub_quiz.get(sub, {})
        q_acc = round(q_info["correct"] / q_info["answered"] * 100, 1) if q_info.get("answered", 0) > 0 else None
        if m_info and m_info["percentage"] < 60:
            reasons.append(f"Marks {m_info['percentage']}%")
        if m_info and (m_info["insem2"] - m_info["insem1"]) <= -3:
            reasons.append(f"InSem drop ({m_info['insem1']}→{m_info['insem2']})")
        if a_info and a_info["total"] > 0 and a_info["rate"] < 75:
            reasons.append(f"Attendance {a_info['rate']}%")
        if q_acc is not None and q_acc < 60:
            reasons.append(f"Quiz accuracy {q_acc}%")
        if reasons:
            weak_subjects.append({
                "subject": sub,
                "marks_pct": m_info["percentage"] if m_info else None,
                "attendance_pct": a_info["rate"] if a_info else None,
                "quiz_accuracy": q_acc,
                "reasons": reasons,
            })

    quiz_ans = int(qa.get("total_answered", 0) or 0)
    quiz_cor = int(qa.get("total_correct", 0) or 0)
    quiz_acc = round(quiz_cor / quiz_ans * 100, 1) if quiz_ans > 0 else 0.0

    return {
        "student": student,
        "avg_attendance": avg_att,
        "avg_percentage": avg_pct,
        "gpa": gpa,
        "internal_delta": internal_delta,
        "attendance_by_subject": att_by_sub,
        "marks_by_subject": marks_by_sub,
        "stage_trend": stage_trend,
        "weak_subjects": weak_subjects,
        "quiz_summary": {
            "total_answered": quiz_ans,
            "total_correct": quiz_cor,
            "accuracy": quiz_acc,
            "xp": int(qa.get("xp", 0) or 0),
            "level": int(qa.get("level", 1) or 1),
            "streak": int(qa.get("streak", 0) or 0),
        },
    }

def hash_pw(pw):
    return generate_password_hash(pw)


def verify_pw(pw, stored_hash):
    if not isinstance(stored_hash, str):
        return False, False

    # Support existing SHA-256 hashes during migration
    legacy_hash = hashlib.sha256(pw.encode()).hexdigest()

    if hmac.compare_digest(stored_hash, legacy_hash):
        return True, True

    # Verify passwords already using Werkzeug hashing
    try:
        return check_password_hash(stored_hash, pw), False
    except (ValueError, TypeError):
        return False, False

def make_marks_entry():
    return {"insem1": 0, "insem_lab": 0, "insem2": 0, "end_sem": 0, "end_lab": 0}

def compute_total(m):
    return (m.get("insem1", 0) + m.get("insem_lab", 0) +
            m.get("insem2", 0) + m.get("end_sem", 0) + m.get("end_lab", 0))

def compute_max():
    return 150

def get_grade(p):
    if p >= 90: return "O"
    if p >= 80: return "A+"
    if p >= 70: return "A"
    if p >= 60: return "B+"
    if p >= 50: return "B"
    if p >= 40: return "C"
    return "F"

def _make_timetable(subs):
    days  = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    slots = ["9:00-10:00", "10:00-11:00", "11:15-12:15", "12:15-1:00", "2:00-3:00", "3:00-4:00"]
    tt    = {day: {} for day in days}
    random.seed(42)
    for day in days:
        for slot in slots:
            if slot == "12:15-1:00":
                tt[day][slot] = "Lunch Break"
            elif random.random() > 0.3 and subs:
                tt[day][slot] = random.choice(subs)
            else:
                tt[day][slot] = "Free"
    return tt

def init_db():
    db = {
        "users": {
            "admin001": {
                "id": "admin001", "role": "admin", "name": "Dr. Rajesh Kumar",
                "email": "admin@edupredict.edu", "password": hash_pw("admin123"),
                "department": "Computer Science", "phone": "9876543210",
                "created_at": str(datetime.now()), "avatar": "RK",
            },
            "fac001": {
                "id": "fac001", "role": "faculty", "name": "Prof. Anitha Rao",
                "email": "anitha@edupredict.edu", "password": hash_pw("faculty123"),
                "department": "Computer Science", "phone": "9876543211",
                "subjects": ["Data Structures", "Algorithms", "ML"],
                "created_at": str(datetime.now()), "avatar": "AR",
            },
            "fac002": {
                "id": "fac002", "role": "faculty", "name": "Prof. Suresh Babu",
                "email": "suresh@edupredict.edu", "password": hash_pw("faculty123"),
                "department": "Computer Science", "phone": "9876543212",
                "subjects": ["DBMS", "OS", "CN"],
                "created_at": str(datetime.now()), "avatar": "SB",
            },
        },
        "faculty": {
            "fac001": {"id": "fac001", "name": "Prof. Anitha Rao",  "email": "anitha@edupredict.edu",
                       "department": "CS", "subjects": ["Data Structures", "Algorithms", "ML"],
                       "phone": "9876543211", "avatar": "AR", "designation": "Associate Professor"},
            "fac002": {"id": "fac002", "name": "Prof. Suresh Babu", "email": "suresh@edupredict.edu",
                       "department": "CS", "subjects": ["DBMS", "OS", "CN"],
                       "phone": "9876543212", "avatar": "SB", "designation": "Assistant Professor"},
        },
        "students": {}, "attendance": {}, "marks": {}, "fees": {},
        "announcements": [], "notifications": {}, "timetable": {},
        "study_materials": [], "feedback": [], "quiz_attempts": {}, "leaderboard": {},
        "courses": {k: list(v) for k, v in SUBJECTS_MAP.items()},
        "audit_logs": [], "intervention_notes": [],
    }

    samples = [
        {"name": "Aisha Sharma",   "email": "aisha@student.edu",  "roll": "CS2021001", "course": "B.Tech CS",  "semester": 6, "phone": "9000000001", "dob": "2002-05-14", "address": "Hyderabad",   "guardian": "Ramesh Sharma",  "guardian_phone": "9000000010", "avatar": "AS"},
        {"name": "Mohammed Ali",   "email": "mali@student.edu",   "roll": "CS2021002", "course": "B.Tech CS",  "semester": 6, "phone": "9000000002", "dob": "2002-08-22", "address": "Secunderabad","guardian": "Ahmed Ali",       "guardian_phone": "9000000020", "avatar": "MA"},
        {"name": "Priya Reddy",    "email": "priya@student.edu",  "roll": "CS2021003", "course": "B.Tech CS",  "semester": 5, "phone": "9000000003", "dob": "2003-01-10", "address": "Warangal",    "guardian": "Srinivas Reddy",  "guardian_phone": "9000000030", "avatar": "PR"},
        {"name": "Vikram Singh",   "email": "vikram@student.edu", "roll": "EC2022001", "course": "B.Tech ECE", "semester": 4, "phone": "9000000004", "dob": "2003-11-30", "address": "Karimnagar",  "guardian": "Balveer Singh",   "guardian_phone": "9000000040", "avatar": "VS"},
        {"name": "Sneha Patel",    "email": "sneha@student.edu",  "roll": "ME2022002", "course": "B.Tech ME",  "semester": 4, "phone": "9000000005", "dob": "2003-07-19", "address": "Nizamabad",   "guardian": "Ravi Patel",      "guardian_phone": "9000000050", "avatar": "SP"},
    ]

    np.random.seed(42)
    today = date.today()

    for i, s in enumerate(samples):
        sid = f"STU{str(i + 1).zfill(4)}"
        db["users"][sid] = {
            "id": sid, "role": "student", "name": s["name"],
            "email": s["email"], "password": hash_pw("student123"),
            "created_at": str(datetime.now()),
        }
        db["students"][sid] = {
            "id": sid, "roll_no": s["roll"], "name": s["name"], "email": s["email"],
            "phone": s["phone"], "dob": s["dob"], "address": s["address"],
            "course": s["course"], "semester": s["semester"],
            "guardian": s["guardian"], "guardian_phone": s["guardian_phone"],
            "avatar": s["avatar"], "admission_year": 2021 + (i % 2),
            "created_at": str(datetime.now()),
        }
        subs = SUBJECTS_MAP.get(s["course"], SUBJECTS_MAP["B.Tech CS"])

        db["attendance"][sid] = {}
        for sub in subs:
            records = []
            for day_off in range(60, 0, -1):
                d = today - timedelta(days=day_off)
                if d.weekday() < 5:
                    records.append({"date": str(d), "status": "present" if np.random.random() < 0.82 else "absent"})
            present = sum(1 for r in records if r["status"] == "present")
            db["attendance"][sid][sub] = {"total": len(records), "present": present, "records": records}

        db["marks"][sid] = {
            sub: {
                "insem1":    int(np.random.randint(14, 25)),
                "insem_lab": int(np.random.randint(14, 25)),
                "insem2":    int(np.random.randint(14, 25)),
                "end_sem":   int(np.random.randint(28, 50)),
                "end_lab":   int(np.random.randint(14, 25)),
            }
            for sub in subs
        }

        db["fees"][sid] = {"total_due": 85000, "paid": 0, "transactions": []}
        paid = int(np.random.choice([0, 42500, 85000]))
        if paid > 0:
            db["fees"][sid]["paid"] = paid
            db["fees"][sid]["transactions"].append({
                "id": str(uuid.uuid4())[:8], "amount": paid, "date": "2024-08-01",
                "mode": "Online", "receipt": f"RCP{i + 1:04d}001", "status": "Paid",
            })

        db["notifications"][sid] = []
        db["timetable"][sid]     = _make_timetable(subs)

        xp = int(np.random.randint(50, 600))
        db["quiz_attempts"][sid] = {
            "total_answered": int(np.random.randint(10, 50)),
            "total_correct":  int(np.random.randint(5, 40)),
            "streak":         int(np.random.randint(0, 10)),
            "xp": xp, "level": 1 + xp // 200, "badges": [],
            "subject_stats": {sub: {"answered": int(np.random.randint(2, 10)), "correct": int(np.random.randint(1, 8))} for sub in subs},
        }
        db["leaderboard"][sid] = {"name": s["name"], "avatar": s["avatar"], "xp": xp, "level": 1 + xp // 200}

    db["announcements"] = [
        {"id": "ann001", "title": "Mid Semester Exams",     "body": "Mid semester exams from 15th Oct. Prepare well!", "date": "2024-09-25", "priority": "high",   "by": "Admin"},
        {"id": "ann002", "title": "Fee Payment Reminder",   "body": "Last date for fee payment is 30th September.",    "date": "2024-09-20", "priority": "medium", "by": "Admin"},
        {"id": "ann003", "title": "Hackathon Registration", "body": "Register for inter-college hackathon by 5th Oct.","date": "2024-09-18", "priority": "low",    "by": "Admin"},
    ]
    db["study_materials"] = [
        {"id": "mat001", "title": "Data Structures Notes", "subject": "Data Structures", "type": "PDF", "url": "#", "uploaded_by": "Admin", "date": "2024-09-10"},
        {"id": "mat002", "title": "DBMS Lab Manual",       "subject": "DBMS",            "type": "PDF", "url": "#", "uploaded_by": "Admin", "date": "2024-09-12"},
    ]
    db["feedback"] = []
    save_db(db)
    return db

DB = load_db()

def current_user():
    uid = session.get("user_id")
    return DB["users"].get(uid) if uid else None

@app.before_request
def enforce_api_roles():
    path = request.path

    protected_routes = {
        "/api/admin/": ("admin",),
        "/api/faculty/": ("faculty", "admin"),
        "/api/student/": ("student",),
        "/api/hdfs/": ("admin",),
    }

    for prefix, allowed_roles in protected_routes.items():
        if path.startswith(prefix):
            user = current_user()

            if not user:
                return jsonify({"error": "Authentication required"}), 401

            if user.get("role") not in allowed_roles:
                return jsonify({"error": "Forbidden"}), 403

    return None

def get_client_ip():
    return request.environ.get("REMOTE_ADDR", "unknown")

# ── Request logging ───────────────────────────────────────────────────────────
@app.before_request
def log_request():
    ip       = get_client_ip()
    method   = request.method
    endpoint = request.endpoint or request.path
    logger.info(f"Request: {method} {endpoint} from IP {ip}")

# ── Health check ──────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({"status": "ok"})

# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    u = current_user()
    if u:
        if u["role"] == "admin":   return redirect("/admin/dashboard")
        if u["role"] == "faculty": return redirect("/faculty/dashboard")
        return redirect("/student/dashboard")
    # ✅ FIX: render login directly instead of redirect to avoid loop
    try:
        return render_template("login.html")
    except Exception as e:
        logger.error(f"Login template error: {e}")
        return "<h2>Login page unavailable</h2>", 500

@app.route("/login")
def login_page():
    try:
        return render_template("login.html")
    except Exception as e:
        logger.error(f"Login template error: {e}")
        return "<h2>Login page unavailable</h2>", 500

@app.route("/unauthorized")
def unauthorized():
    return "<h2>403 Unauthorized</h2><a href='/login'>Back to Login</a>", 403

# ── Dynamic page routes ───────────────────────────────────────────────────────
# ✅ FIX: unique endpoint name derived from URL path (not template name)
#         and proper closure using default-argument capture of t and r
_PAGE_ROUTES = [
    ("/admin/dashboard",    "admin_dashboard.html",    ["admin"]),
    ("/admin/students",     "admin_students.html",     ["admin"]),
    ("/admin/attendance",   "admin_attendance.html",   ["admin"]),
    ("/admin/marks",        "admin_marks.html",        ["admin"]),
    ("/admin/fees",         "admin_fees.html",         ["admin"]),
    ("/admin/predict",      "admin_predict.html",      ["admin"]),
    ("/admin/announcements","admin_announcements.html",["admin"]),
    ("/admin/reports",      "admin_reports.html",      ["admin"]),
    ("/admin/timetable",    "admin_timetable.html",    ["admin"]),
    ("/admin/faculty",      "admin_faculty.html",      ["admin"]),
    ("/faculty/dashboard",     "faculty_dashboard.html",     ["faculty", "admin"]),
    ("/faculty/attendance",    "faculty_attendance.html",    ["faculty", "admin"]),
    ("/faculty/marks",         "faculty_marks.html",         ["faculty", "admin"]),
    ("/faculty/announcements", "faculty_announcements.html", ["faculty", "admin"]),
    ("/student/dashboard",  "student_dashboard.html",  ["student"]),
    ("/student/attendance", "student_attendance.html", ["student"]),
    ("/student/marks",      "student_marks.html",      ["student"]),
    ("/student/fees",       "student_fees.html",       ["student"]),
    ("/student/profile",    "student_profile.html",    ["student"]),
    ("/student/timetable",  "student_timetable.html",  ["student"]),
    ("/student/materials",  "student_materials.html",  ["student"]),
    ("/student/quiz",       "student_quiz.html",       ["student"]),
]

def _make_page_view(template, allowed_roles):
    """
    ✅ FIX: uses default-argument capture (template=template, roles=allowed_roles)
    so each closure correctly captures its own template and roles,
    not the last values from the loop.
    """
    def page_view(template=template, roles=allowed_roles):
        u = current_user()
        if not u or u["role"] not in roles:
            logger.warning(f"Unauthorized access attempt to {template} from IP {get_client_ip()}")
            return redirect("/login")
        try:
            return render_template(template, user=u)
        except Exception as e:
            logger.error(f"Template render error for {template}: {e}")
            return f"<h2>Page error: {template}</h2><a href='/'>Home</a>", 500
    return page_view

for _path, _tpl, _roles in _PAGE_ROUTES:
    # ✅ FIX: endpoint name derived from URL path, guaranteed unique
    _endpoint = "page" + _path.replace("/", "_")
    _view_func = _make_page_view(_tpl, _roles)
    _view_func.__name__ = _endpoint          # Flask uses __name__ as endpoint key
    app.add_url_rule(_path, endpoint=_endpoint, view_func=_view_func)

@app.route("/logout", methods=["POST"])
def logout():
    uid = session.get("user_id")
    ip = get_client_ip()

    if uid:
        logger.info(
            f"User logout: {uid} "
            f"({DB['users'].get(uid, {}).get('email', 'unknown')}) "
            f"from IP {ip}"
        )

    session.clear()
    return redirect("/login")

# ── HADOOP API ────────────────────────────────────────────────────────────────
@app.route("/api/hdfs/list", methods=["POST"])
def api_hdfs_list():
    ip = get_client_ip()
    logger.info(f"HDFS list request from IP {ip}")
    data = request.get_json(force=True) or {}
    b    = {k: clean_input(v) for k, v in data.items()}
    path = b.get("path", "/")
    if not path:
        logger.warning(f"HDFS empty path from IP {ip}")
        return jsonify({"error": "Path cannot be empty"}), 400
    try:
        result = subprocess.run(
            ["hdfs", "dfs", "-ls", path],
            capture_output=True, text=True,
        )
        logger.info(f"HDFS ls {path} completed from IP {ip}")
        return jsonify({
            "output": result.stdout if result.stdout else "No files found",
            "error":  result.stderr,
        })
    except FileNotFoundError:
        logger.error(f"HDFS binary not found (Hadoop not installed) from IP {ip}")
        return jsonify({"error": "Hadoop not installed on this server"}), 503
    except Exception as e:
        logger.error(f"HDFS ls error for path {path} from IP {ip}: {e}")
        return jsonify({"error": str(e)}), 500

# ── AUTH API ──────────────────────────────────────────────────────────────────
@app.route("/api/auth/login", methods=["POST"])
def api_login():
    ip = get_client_ip()
    try:
        raw   = request.get_json(force=True) or {}
        b     = {k: clean_input(v) for k, v in raw.items()}
        email = b.get("email", "").lower().strip()
        pw    = b.get("password", "").strip()
        logger.info(f"Login attempt for {email} from IP {ip}")
        if not email or not pw:
            logger.warning(f"Login attempt with missing credentials from IP {ip}")
            return jsonify({"error": "Email and password required"}), 400
        for uid, u in DB["users"].items():
            if u.get("email", "").lower() == email:
                valid, needs_upgrade = verify_pw(
                    pw,
                    u.get("password", "")
                )

                if valid:
                    if needs_upgrade:
                        u["password"] = hash_pw(pw)
                        save_db(DB)

                    session.clear()
                    session.permanent = True
                    session["user_id"] = uid

                    logger.info(
                        f"Login successful: {uid} ({u['role']}) {u['name']} from IP {ip}"
                    )

                    return jsonify({
                        "success": True,
                        "role": u["role"],
                        "name": u["name"]
                    })

        logger.warning(f"Login failed for {email} from IP {ip}")
        return jsonify({"error": "Invalid credentials"}), 401
    except Exception as e:
        logger.error(f"Login error from IP {ip}: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/api/auth/me")
def api_me():
    u = current_user()
    if not u:
        return jsonify({"error": "Not logged in"}), 401
    return jsonify({"id": session["user_id"], "name": u["name"], "role": u["role"], "email": u.get("email", "")})

# ── ADMIN API ─────────────────────────────────────────────────────────────────
@app.route("/api/admin/stats")
def api_admin_stats():
    total = len(DB["students"])
    att_rates = [
        sum(d["present"] / d["total"] * 100 for d in subs.values() if d["total"] > 0) /
        max(1, len([d for d in subs.values() if d["total"] > 0]))
        for subs in DB["attendance"].values()
    ]
    avg_att = round(sum(att_rates) / len(att_rates), 1) if att_rates else 0
    fee_total = sum(f.get("total_due", 0) for f in DB["fees"].values())
    fee_paid = sum(f.get("paid", 0) for f in DB["fees"].values())
    passing = sum(
        1 for sid, marks in DB["marks"].items()
        if marks and sum(compute_total(normalize_mark_entry(m)) for m in marks.values()) / len(marks) / compute_max() * 100 >= 40
    )

    course_dist = {}
    low_att_students = 0
    at_risk_students = 0
    all_mark_pcts = []
    for sid, s in DB["students"].items():
        c = s.get("course", "Unassigned")
        course_dist[c] = course_dist.get(c, 0) + 1
        snap = compute_student_snapshot(sid)
        if snap["avg_attendance"] < 75:
            low_att_students += 1
        if snap["marks_by_subject"]:
            all_mark_pcts.append(snap["avg_percentage"])
        if snap["avg_attendance"] < 75 or (snap["marks_by_subject"] and snap["avg_percentage"] < 55) or snap["internal_delta"] <= -5:
            at_risk_students += 1

    meta = ARTIFACTS.get("metadata", {})
    best_model = meta.get("best_model", "logistic_regression")
    best_acc = round(meta.get("model_results", {}).get(best_model, {}).get("accuracy", 0) * 100, 2)

    return jsonify({
        "total_students": total,
        "avg_attendance": avg_att,
        "avg_marks": round(sum(all_mark_pcts) / len(all_mark_pcts), 1) if all_mark_pcts else 0,
        "fee_collection": fee_paid,
        "fee_pending": fee_total - fee_paid,
        "passing_students": passing,
        "total_faculty": len(DB.get("faculty", {})),
        "recent_announcements": len(DB["announcements"]),
        "course_distribution": course_dist,
        "low_attendance_students": low_att_students,
        "at_risk_students": at_risk_students,
        "best_model": best_model,
        "best_model_accuracy": best_acc,
    })

@app.route("/api/admin/students", methods=["GET"])
def api_admin_students():
    result = []
    for sid, s in DB["students"].items():
        snap = compute_student_snapshot(sid)
        fee = DB["fees"].get(sid, {})
        due = fee.get("total_due", 0)
        paid = fee.get("paid", 0)
        result.append({
            **s,
            "avg_attendance": snap["avg_attendance"],
            "avg_percentage": snap["avg_percentage"],
            "gpa": snap["gpa"],
            "weak_subjects_count": len(snap["weak_subjects"]),
            "fee_status": "Paid" if paid >= due else ("Partial" if paid > 0 else "Unpaid"),
        })
    return jsonify(result)

def _create_student_record(b):
    name = clean_input(b.get("name", ""))
    if not name:
        return None, "Student name is required"
    try:
        semester = int(b.get("semester", 1))
    except (ValueError, TypeError):
        return None, "Semester must be an integer between 1 and 8"
    if not 1 <= semester <= 8:
        return None, "Semester must be between 1 and 8"

    sid = next_id(DB["students"], "STU", 4)
    email = clean_input(b.get("email", "")).lower() or f"{sid.lower()}@student.edu"
    if any(u.get("email", "").lower() == email for u in DB["users"].values()):
        return None, f"Email already exists: {email}"

    roll_no = clean_input(b.get("roll_no", "")) or sid
    if any(st.get("roll_no", "").lower() == roll_no.lower() for st in DB["students"].values()):
        return None, f"Roll number already exists: {roll_no}"

    course = clean_input(b.get("course", "B.Tech CS")) or "B.Tech CS"
    avatar = "".join(w[0] for w in name.split()[:2]).upper() or "ST"

    DB["users"][sid] = {
        "id": sid, "role": "student", "name": name,
        "email": email, "password": hash_pw("student123"),
        "created_at": str(datetime.now()),
    }
    DB["students"][sid] = {
        "id": sid, "roll_no": roll_no, "name": name,
        "email": email, "phone": clean_input(b.get("phone", "")),
        "dob": clean_input(b.get("dob", "")), "address": clean_input(b.get("address", "")),
        "course": course, "semester": semester,
        "guardian": clean_input(b.get("guardian", "")),
        "guardian_phone": clean_input(b.get("guardian_phone", "")),
        "avatar": avatar, "admission_year": datetime.now().year,
        "created_at": str(datetime.now()),
    }
    subs = get_course_subjects(course) or ["Subject 1"]
    DB["attendance"][sid] = {s: {"total": 0, "present": 0, "records": []} for s in subs}
    DB["marks"][sid] = {s: make_marks_entry() for s in subs}
    DB["fees"][sid] = {"total_due": 85000, "paid": 0, "transactions": []}
    DB["notifications"][sid] = []
    DB.setdefault("timetable", {})[sid] = _make_timetable(subs)
    DB["quiz_attempts"][sid] = {
        "total_answered": 0, "total_correct": 0, "streak": 0,
        "xp": 0, "level": 1, "badges": [],
        "subject_stats": {s: {"answered": 0, "correct": 0} for s in subs},
    }
    DB["leaderboard"][sid] = {"name": name, "avatar": avatar, "xp": 0, "level": 1}
    return sid, None

@app.route("/api/admin/students", methods=["POST"])
def api_admin_add_student():
    ip = get_client_ip()
    logger.info(f"Admin add student request from IP {ip}")
    try:
        raw = request.get_json(force=True) or {}
        if not isinstance(raw, dict):
            return jsonify({"error": "Invalid request body"}), 400
        b = {k: clean_input(v) for k, v in raw.items()}
        sid, err = _create_student_record(b)
        if err:
            return jsonify({"error": err}), 400
        log_audit("create_student", sid, f"Added {DB['students'][sid]['name']} ({DB['students'][sid]['course']})")
        save_db(DB)
        logger.info(f"Student added: {sid} ({DB['students'][sid]['name']}) by IP {ip}")
        return jsonify({"success": True, "id": sid})
    except Exception as e:
        logger.error(f"Error adding student from IP {ip}: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/api/admin/students/import", methods=["POST"])
def api_admin_import_students():
    raw = request.get_json(silent=True) or {}
    csv_text = raw.get("csv_text", "")
    rows = raw.get("rows")
    if isinstance(csv_text, str) and csv_text.strip():
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        rows = [dict(r) for r in reader]
    if not isinstance(rows, list) or not rows:
        return jsonify({"error": "Provide non-empty CSV text or rows array"}), 400
    if len(rows) > 200:
        return jsonify({"error": "Maximum 200 students per CSV import"}), 400

    added = []
    errors = []
    for idx, r in enumerate(rows, start=1):
        if not isinstance(r, dict):
            errors.append(f"Row {idx}: invalid format")
            continue
        cleaned = {str(k).strip().lower(): clean_input(v) for k, v in r.items() if k}
        sid, err = _create_student_record(cleaned)
        if err:
            errors.append(f"Row {idx}: {err}")
        else:
            added.append(sid)

    if added:
        log_audit("import_students", f"{len(added)} students", f"IDs: {', '.join(added[:5])}")
        save_db(DB)
    return jsonify({"success": True, "added": len(added), "ids": added, "errors": errors})

@app.route("/api/admin/students/<sid>", methods=["PUT"])
def api_admin_update_student(sid):
    if sid not in DB["students"]:
        return jsonify({"error": "Not found"}), 404
    raw = request.get_json(silent=True)
    if not isinstance(raw, dict):
        return jsonify({"error": "Invalid request body"}), 400
    b = {k: clean_input(v) for k, v in raw.items()}

    if "semester" in b:
        try:
            sem = int(b["semester"])
        except (ValueError, TypeError):
            return jsonify({"error": "Semester must be an integer between 1 and 8"}), 400
        if not 1 <= sem <= 8:
            return jsonify({"error": "Semester must be between 1 and 8"}), 400
        b["semester"] = sem

    if "name" in b and not b["name"]:
        return jsonify({"error": "Name cannot be empty"}), 400

    old_course = DB["students"][sid].get("course")
    for k in ["name", "phone", "address", "course", "semester", "guardian", "guardian_phone", "dob"]:
        if k in b:
            DB["students"][sid][k] = b[k]
            if k == "name":
                if sid in DB["users"]:
                    DB["users"][sid]["name"] = b[k]
                avatar = "".join(w[0] for w in b[k].split()[:2]).upper() or "ST"
                DB["students"][sid]["avatar"] = avatar
                if sid in DB.get("leaderboard", {}):
                    DB["leaderboard"][sid]["name"] = b[k]
                    DB["leaderboard"][sid]["avatar"] = avatar

    new_course = DB["students"][sid].get("course")
    if new_course and new_course != old_course:
        for sub in get_course_subjects(new_course):
            DB["attendance"].setdefault(sid, {}).setdefault(sub, {"total": 0, "present": 0, "records": []})
            DB["marks"].setdefault(sid, {}).setdefault(sub, make_marks_entry())

    log_audit("update_student", sid, f"Updated fields: {', '.join(sorted(b.keys()))}")
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/students/<sid>", methods=["DELETE"])
def api_admin_delete_student(sid):
    ip = get_client_ip()
    logger.info(f"Admin delete student {sid} from IP {ip}")
    if sid not in DB["students"]:
        return jsonify({"error": "Not found"}), 404
    try:
        name = DB["students"][sid].get("name", sid)
        for c in ["students", "attendance", "marks", "fees", "notifications",
                  "timetable", "quiz_attempts", "leaderboard"]:
            DB.get(c, {}).pop(sid, None)
        DB["users"].pop(sid, None)
        log_audit("delete_student", sid, f"Removed {name}")
        save_db(DB)
        logger.info(f"Student {sid} deleted by IP {ip}")
        return jsonify({"success": True})
    except Exception as e:
        logger.error(f"Error deleting student {sid} from IP {ip}: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/api/admin/attendance")
def api_admin_attendance():
    result = {}
    for sid, s in DB["students"].items():
        att     = DB["attendance"].get(sid, {})
        rates   = {sub: round(d["present"] / d["total"] * 100, 1) if d["total"] > 0 else 0 for sub, d in att.items()}
        overall = round(sum(rates.values()) / len(rates), 1) if rates else 0
        result[sid] = {"name": s["name"], "roll_no": s["roll_no"], "avatar": s.get("avatar", ""),
                       "subjects": att, "rates": rates, "overall": overall}
    return jsonify(result)

@app.route("/api/admin/attendance/<sid>", methods=["PUT"])
def api_admin_update_attendance(sid):
    if sid not in DB["attendance"]:
        return jsonify({"error": "Not found"}), 404
    b = request.get_json(silent=True) or {}
    subject = clean_input(b.get("subject", ""))
    action = clean_input(b.get("action", ""))
    date_str = clean_input(b.get("date", str(date.today())))
    if not subject:
        return jsonify({"error": "Subject is required"}), 400
    if action not in ("present", "absent"):
        return jsonify({"error": "Action must be present or absent"}), 400
    if not isinstance(date_str, str) or not date_str:
        return jsonify({"error": "Invalid date"}), 400
    if subject not in DB["attendance"][sid]:
        DB["attendance"][sid][subject] = {"total": 0, "present": 0, "records": []}
    att = DB["attendance"][sid][subject]
    att["total"] += 1
    if action == "present":
        att["present"] += 1
    att["records"].append({"date": date_str, "status": action})
    rate = att["present"] / att["total"] * 100
    if rate < 75:
        DB["notifications"].setdefault(sid, []).append({
            "id": str(uuid.uuid4())[:8], "type": "warning",
            "msg": f"Attendance in {subject} is {rate:.1f}% — below 75%!",
            "date": str(date.today()), "read": False,
        })
    log_audit("update_attendance", sid, f"{subject}: {action} ({date_str})")
    save_db(DB)
    return jsonify({"success": True, "rate": round(rate, 1)})

@app.route("/api/admin/marks")
def api_admin_marks():
    result = {}
    for sid, s in DB["students"].items():
        marks       = DB["marks"].get(sid, {})
        subjects_out = {}
        for sub, m in marks.items():
            norm = normalize_mark_entry(m)
            if norm != m:
                DB["marks"][sid][sub] = norm
            total = compute_total(norm)
            pct   = round(total / compute_max() * 100, 1)
            subjects_out[sub] = {**norm, "total": total, "max": compute_max(), "percentage": pct, "grade": get_grade(pct)}
        result[sid] = {"name": s["name"], "roll_no": s["roll_no"], "avatar": s.get("avatar", ""), "subjects": subjects_out}
    save_db(DB)
    return jsonify(result)

@app.route("/api/admin/marks/<sid>", methods=["PUT"])
def api_admin_update_marks(sid):
    if sid not in DB["marks"]:
        return jsonify({"error": "Not found"}), 404
    b = request.get_json(silent=True)
    if not isinstance(b, dict):
        return jsonify({"error": "Invalid request body"}), 400
    subject = clean_input(b.get("subject", ""))
    if not subject:
        return jsonify({"error": "Subject is required"}), 400
    validated, err = validate_marks_payload(b)
    if err:
        return jsonify({"error": err}), 400
    if subject not in DB["marks"][sid]:
        DB["marks"][sid][subject] = make_marks_entry()
    DB["marks"][sid][subject].update(validated)
    log_audit("update_marks", sid, f"Updated {subject} marks")
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/faculty", methods=["GET"])
def api_admin_get_faculty():
    return jsonify(list(DB.get("faculty", {}).values()))

@app.route("/api/admin/faculty", methods=["POST"])
def api_admin_add_faculty():
    ip = get_client_ip()
    logger.info(f"Admin add faculty request from IP {ip}")
    try:
        raw = request.get_json(force=True) or {}
        if not isinstance(raw, dict):
            return jsonify({"error": "Invalid request body"}), 400
        b = {k: clean_input(v) for k, v in raw.items()}
        name = b.get("name", "")
        if not name:
            return jsonify({"error": "Faculty name is required"}), 400
        fid = next_id(DB.get("faculty", {}), "fac", 3)
        email = (b.get("email") or f"{fid}@edupredict.edu").lower()
        if any(u.get("email", "").lower() == email for u in DB["users"].values()):
            return jsonify({"error": f"Email already exists: {email}"}), 400
        subjects = b.get("subjects", [])
        if isinstance(subjects, str):
            subjects = [clean_input(s) for s in subjects.split(",") if clean_input(s)]
        elif isinstance(subjects, list):
            subjects = [clean_input(str(s)) for s in subjects if clean_input(str(s))]
        else:
            subjects = []
        avatar = "".join(w[0] for w in name.split()[:2]).upper() or "FC"
        DB["users"][fid] = {
            "id": fid, "role": "faculty", "name": name,
            "email": email, "password": hash_pw("faculty123"),
            "created_at": str(datetime.now()),
        }
        DB.setdefault("faculty", {})[fid] = {
            "id": fid, "name": name, "email": email,
            "department": b.get("department", "CS"),
            "subjects":   subjects,
            "phone":      b.get("phone", ""),
            "avatar":     avatar,
            "designation": b.get("designation", "Assistant Professor"),
        }
        log_audit("create_faculty", fid, f"Added {name} ({', '.join(subjects) or 'No subjects'})")
        save_db(DB)
        logger.info(f"Faculty added: {fid} ({name}) by IP {ip}")
        return jsonify({"success": True, "id": fid})
    except Exception as e:
        logger.error(f"Error adding faculty from IP {ip}: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/api/admin/faculty/<fid>", methods=["PUT"])
def api_admin_update_faculty(fid):
    if fid not in DB.get("faculty", {}):
        return jsonify({"error": "Not found"}), 404
    raw = request.get_json(silent=True)
    if not isinstance(raw, dict):
        return jsonify({"error": "Invalid request body"}), 400
    b = {k: clean_input(v) for k, v in raw.items()}
    if "name" in b and not b["name"]:
        return jsonify({"error": "Name cannot be empty"}), 400
    if "subjects" in b:
        subs = b["subjects"]
        if isinstance(subs, str):
            b["subjects"] = [clean_input(s) for s in subs.split(",") if clean_input(s)]
        elif isinstance(subs, list):
            b["subjects"] = [clean_input(str(s)) for s in subs if clean_input(str(s))]
        else:
            return jsonify({"error": "Subjects must be a list"}), 400
    for k in ["name", "phone", "department", "subjects", "designation"]:
        if k in b:
            DB["faculty"][fid][k] = b[k]
            if k == "name":
                DB["faculty"][fid]["avatar"] = "".join(w[0] for w in b[k].split()[:2]).upper() or "FC"
                if fid in DB["users"]:
                    DB["users"][fid]["name"] = b[k]
            if k == "subjects" and fid in DB["users"]:
                DB["users"][fid]["subjects"] = b[k]
    log_audit("update_faculty", fid, f"Updated {DB['faculty'][fid]['name']}")
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/faculty/<fid>", methods=["DELETE"])
def api_admin_delete_faculty(fid):
    ip = get_client_ip()
    if fid not in DB.get("faculty", {}):
        return jsonify({"error": "Not found"}), 404
    name = DB["faculty"][fid].get("name", fid)
    logger.info(f"Admin delete faculty {fid} from IP {ip}")
    DB.get("faculty", {}).pop(fid, None)
    DB["users"].pop(fid, None)
    log_audit("delete_faculty", fid, f"Removed {name}")
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/courses", methods=["GET"])
def api_admin_get_courses():
    courses = get_courses_map()
    return jsonify({
        "courses": courses,
        "all_subjects": sorted({sub for subs in courses.values() for sub in subs}),
    })

@app.route("/api/admin/courses", methods=["POST"])
def api_admin_add_course():
    b = request.get_json(silent=True) or {}
    name = clean_input(b.get("name", ""))
    subs_raw = b.get("subjects", [])
    if not name:
        return jsonify({"error": "Course name is required"}), 400
    if isinstance(subs_raw, str):
        subs = [clean_input(s) for s in subs_raw.split(",") if clean_input(s)]
    elif isinstance(subs_raw, list):
        subs = [clean_input(str(s)) for s in subs_raw if clean_input(str(s))]
    else:
        return jsonify({"error": "Subjects must be a list or comma-separated text"}), 400
    courses = get_courses_map()
    courses[name] = list(dict.fromkeys(subs))
    for sid, st in DB["students"].items():
        if st.get("course") == name:
            for sub in courses[name]:
                DB["attendance"].setdefault(sid, {}).setdefault(sub, {"total": 0, "present": 0, "records": []})
                DB["marks"].setdefault(sid, {}).setdefault(sub, make_marks_entry())
    log_audit("save_course", name, f"Subjects: {', '.join(courses[name])}")
    save_db(DB)
    return jsonify({"success": True, "courses": courses})

@app.route("/api/admin/courses/<path:course_name>", methods=["DELETE"])
def api_admin_delete_course(course_name):
    courses = get_courses_map()
    if course_name not in courses:
        return jsonify({"error": "Course not found"}), 404
    if any(s.get("course") == course_name for s in DB["students"].values()):
        return jsonify({"error": "Cannot delete a course with enrolled students"}), 400
    courses.pop(course_name, None)
    log_audit("delete_course", course_name, "Removed empty course")
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/audit-logs", methods=["GET"])
def api_admin_audit_logs():
    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 300)
    except (ValueError, TypeError):
        limit = 50
    return jsonify(DB.get("audit_logs", [])[:limit])

@app.route("/api/admin/analytics", methods=["GET"])
def api_admin_analytics():
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    subject_totals = {}
    course_stats = {}
    at_risk_list = []

    for sid, s in DB["students"].items():
        snap = compute_student_snapshot(sid)
        course = s.get("course", "Unassigned")
        cs = course_stats.setdefault(course, {"students": 0, "att_sum": 0.0, "marks_sum": 0.0})
        cs["students"] += 1
        cs["att_sum"] += snap["avg_attendance"]
        cs["marks_sum"] += snap["avg_percentage"]

        if snap["avg_attendance"] < 75 or (snap["marks_by_subject"] and snap["avg_percentage"] < 45):
            risk = "High"
        elif snap["avg_attendance"] < 82 or (snap["marks_by_subject"] and snap["avg_percentage"] < 60) or snap["internal_delta"] <= -4:
            risk = "Medium"
        else:
            risk = "Low"
        risk_counts[risk] += 1

        if risk in ("High", "Medium"):
            at_risk_list.append({
                "sid": sid, "name": s["name"], "roll_no": s["roll_no"],
                "course": course, "risk": risk,
                "avg_attendance": snap["avg_attendance"],
                "avg_percentage": snap["avg_percentage"],
                "internal_delta": snap["internal_delta"],
                "weak_count": len(snap["weak_subjects"]),
            })

        for sub, m in snap["marks_by_subject"].items():
            st = subject_totals.setdefault(sub, {"marks_sum": 0.0, "marks_n": 0, "att_sum": 0.0, "att_n": 0})
            st["marks_sum"] += m["percentage"]
            st["marks_n"] += 1
        for sub, a in snap["attendance_by_subject"].items():
            st = subject_totals.setdefault(sub, {"marks_sum": 0.0, "marks_n": 0, "att_sum": 0.0, "att_n": 0})
            if a["total"] > 0:
                st["att_sum"] += a["rate"]
                st["att_n"] += 1

    subject_averages = [
        {
            "subject": sub,
            "avg_marks": round(d["marks_sum"] / d["marks_n"], 1) if d["marks_n"] else 0,
            "avg_attendance": round(d["att_sum"] / d["att_n"], 1) if d["att_n"] else 0,
            "students": max(d["marks_n"], d["att_n"]),
        }
        for sub, d in sorted(subject_totals.items())
    ]

    course_summary = [
        {
            "course": c,
            "students": d["students"],
            "avg_attendance": round(d["att_sum"] / d["students"], 1) if d["students"] else 0,
            "avg_marks": round(d["marks_sum"] / d["students"], 1) if d["students"] else 0,
        }
        for c, d in sorted(course_stats.items())
    ]

    at_risk_list.sort(key=lambda x: (0 if x["risk"] == "High" else 1, x["avg_percentage"]))
    return jsonify({
        "risk_distribution": risk_counts,
        "subject_averages": subject_averages,
        "course_summary": course_summary,
        "at_risk_students": at_risk_list[:15],
    })

@app.route("/api/admin/reports/attendance")
def api_reports_attendance():
    period     = request.args.get("period", "day")
    target     = request.args.get("date", str(date.today()))
    sid_filter = request.args.get("sid", "")
    try:
        target_date = datetime.strptime(target, "%Y-%m-%d").date()
    except Exception:
        target_date = date.today()
    if period == "day":
        dates_range = [target_date]
    elif period == "week":
        start       = target_date - timedelta(days=target_date.weekday())
        dates_range = [start + timedelta(days=i) for i in range(7)]
    else:
        start = target_date.replace(day=1)
        end   = start.replace(month=start.month + 1) if start.month < 12 else start.replace(year=start.year + 1, month=1)
        dates_range = [start + timedelta(days=i) for i in range((end - start).days)]
    date_strs = {str(d) for d in dates_range}
    report    = []
    for sid, s in DB["students"].items():
        if sid_filter and sid != sid_filter:
            continue
        att          = DB["attendance"].get(sid, {})
        student_data = {"sid": sid, "name": s["name"], "roll_no": s["roll_no"], "avatar": s.get("avatar", ""), "subjects": {}}
        for sub, d in att.items():
            recs    = [r for r in d.get("records", []) if r["date"] in date_strs]
            present = sum(1 for r in recs if r["status"] == "present")
            total   = len(recs)
            student_data["subjects"][sub] = {
                "records": recs, "present": present, "total": total,
                "rate":    round(present / total * 100, 1) if total > 0 else None,
            }
        report.append(student_data)
    return jsonify({"period": period, "dates": [str(d) for d in dates_range], "report": report})

@app.route("/api/admin/reports/marks")
def api_reports_marks():
    sid_filter = request.args.get("sid", "")
    report     = []
    for sid, s in DB["students"].items():
        if sid_filter and sid != sid_filter:
            continue
        marks        = DB["marks"].get(sid, {})
        subjects_out = {}
        for sub, m in marks.items():
            if "mid1" in m and "insem1" not in m:
                m = {"insem1": m.get("mid1", 0), "insem_lab": 0,
                     "insem2": m.get("mid2", 0), "end_sem": m.get("final", 0),
                     "end_lab": m.get("assignment", 0)}
            total = compute_total(m)
            pct   = round(total / compute_max() * 100, 1)
            subjects_out[sub] = {**m, "total": total, "percentage": pct, "grade": get_grade(pct)}
        report.append({"sid": sid, "name": s["name"], "roll_no": s["roll_no"], "avatar": s.get("avatar", ""), "subjects": subjects_out})
    return jsonify({"report": report})

@app.route("/api/admin/reports/summary")
def api_reports_summary():
    period = request.args.get("period", "week")
    today  = date.today()
    if period == "week":
        start = today - timedelta(days=today.weekday())
        dates = {str(start + timedelta(days=i)) for i in range(7)}
        label = f"Week of {start.strftime('%d %b %Y')}"
    elif period == "month":
        start = today.replace(day=1)
        dates = {str(start + timedelta(days=i)) for i in range(32) if (start + timedelta(days=i)).month == start.month}
        label = today.strftime("%B %Y")
    else:
        dates = {str(today)}
        label = today.strftime("%d %B %Y")
    total_present = total_absent = 0
    low_att = []
    for sid, subs in DB["attendance"].items():
        s_present = s_total = 0
        for sub, d in subs.items():
            recs       = [r for r in d.get("records", []) if r["date"] in dates]
            s_present += sum(1 for r in recs if r["status"] == "present")
            s_total   += len(recs)
        total_present += s_present
        total_absent  += (s_total - s_present)
        if s_total > 0 and s_present / s_total * 100 < 75:
            st = DB["students"].get(sid, {})
            low_att.append({"name": st.get("name", ""), "roll_no": st.get("roll_no", ""),
                            "rate": round(s_present / s_total * 100, 1)})
    return jsonify({
        "period": period, "label": label,
        "total_present":  total_present, "total_absent": total_absent,
        "attendance_rate": round(total_present / (total_present + total_absent) * 100, 1)
                          if (total_present + total_absent) > 0 else 0,
        "low_attendance_students": low_att,
    })

@app.route("/api/admin/fees")
def api_admin_fees():
    result = []
    for sid, s in DB["students"].items():
        fee  = DB["fees"].get(sid, {})
        due  = fee.get("total_due", 0)
        paid = fee.get("paid", 0)
        result.append({
            "id": sid, "name": s["name"], "roll_no": s["roll_no"],
            "avatar": s.get("avatar", ""), "course": s.get("course", ""),
            "total_due": due, "paid": paid, "balance": due - paid,
            "status": "Paid" if paid >= due else ("Partial" if paid > 0 else "Unpaid"),
            "transactions": fee.get("transactions", []),
        })
    return jsonify(result)

@app.route("/api/admin/fees/<sid>", methods=["POST"])
def api_admin_add_payment(sid):
    if sid not in DB["fees"]:
        return jsonify({"error": "Not found"}), 404
    b = request.get_json(silent=True) or {}
    try:
        amount = int(b.get("amount", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid amount"}), 400
    if amount <= 0:
        return jsonify({"error": "Amount must be greater than zero"}), 400
    txn_id  = str(uuid.uuid4())[:8].upper()
    receipt = f"RCP{sid[-4:]}{len(DB['fees'][sid]['transactions']) + 1:03d}"
    DB["fees"][sid]["paid"] += amount
    mode = clean_input(b.get("mode", "Cash")) or "Cash"
    DB["fees"][sid]["transactions"].append({
        "id": txn_id, "amount": amount, "date": str(date.today()),
        "mode": mode, "receipt": receipt, "status": "Paid",
    })
    DB["notifications"].setdefault(sid, []).append({
        "id": str(uuid.uuid4())[:8], "type": "success",
        "msg": f"Fee payment of ₹{amount:,} received. Receipt: {receipt}",
        "date": str(date.today()), "read": False,
    })
    log_audit("record_payment", sid, f"₹{amount:,} via {mode} ({receipt})")
    save_db(DB)
    return jsonify({"success": True, "receipt": receipt})

@app.route("/api/admin/announcements", methods=["GET"])
def api_admin_get_announcements():
    return jsonify(DB["announcements"])

@app.route("/api/admin/announcements", methods=["POST"])
def api_admin_add_announcement():
    b = {k: clean_input(v) for k, v in (request.get_json(silent=True) or {}).items()}
    if not b.get("title") or not b.get("body"):
        return jsonify({"error": "Title and body are required"}), 400
    priority = b.get("priority", "medium")
    if priority not in ("low", "medium", "high"):
        priority = "medium"
    u = current_user()
    ann = {
        "id": str(uuid.uuid4())[:8], "title": b["title"],
        "body": b["body"], "priority": priority,
        "date": str(date.today()), "by": u["name"] if u else "Admin",
    }
    DB["announcements"].insert(0, ann)
    for sid in DB["students"]:
        DB["notifications"].setdefault(sid, []).append({
            "id": str(uuid.uuid4())[:8], "type": "info",
            "msg": f"New: {ann['title']}", "date": str(date.today()), "read": False,
        })
    log_audit("publish_announcement", ann["id"], ann["title"])
    save_db(DB)
    return jsonify({"success": True, "id": ann["id"]})

@app.route("/api/admin/announcements/<aid>", methods=["DELETE"])
def api_admin_delete_announcement(aid):
    DB["announcements"] = [a for a in DB["announcements"] if a["id"] != aid]
    log_audit("delete_announcement", aid, "Removed announcement")
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/materials", methods=["GET"])
def api_admin_get_materials():
    return jsonify(DB.get("study_materials", []))

@app.route("/api/admin/materials", methods=["POST"])
def api_admin_add_material():
    b = {k: clean_input(v) for k, v in (request.get_json(force=True) or {}).items()}
    u = current_user()
    mat = {
        "id": str(uuid.uuid4())[:8], "title": b.get("title", ""),
        "subject": b.get("subject", ""), "type": b.get("type", "PDF"),
        "url": b.get("url", "#"), "description": b.get("description", ""),
        "uploaded_by": u["name"] if u else "Admin", "date": str(date.today()),
    }
    DB.setdefault("study_materials", []).insert(0, mat)
    save_db(DB)
    return jsonify({"success": True, "id": mat["id"]})

@app.route("/api/admin/materials/<mid>", methods=["DELETE"])
def api_admin_delete_material(mid):
    DB["study_materials"] = [m for m in DB.get("study_materials", []) if m["id"] != mid]
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/admin/timetable/<sid>")
def api_admin_timetable(sid):
    return jsonify(DB.get("timetable", {}).get(sid, {}))

@app.route("/api/admin/timetable/<sid>", methods=["PUT"])
def api_admin_update_timetable(sid):
    DB.setdefault("timetable", {})[sid] = request.get_json(force=True)
    save_db(DB)
    return jsonify({"success": True})

def build_prediction_payload(features, model_name=None):
    meta = ARTIFACTS.get("metadata", {})
    chosen = model_name if model_name in MODEL_MAP else meta.get("best_model", "logistic_regression")
    if chosen not in MODEL_MAP:
        chosen = "random_forest"
    row = [float(features.get(f, 0)) for f in FEATURE_COLS]
    X = np.array(row).reshape(1, -1)
    if chosen in ["logistic_regression", "svm"] and "scaler" in ARTIFACTS:
        X = ARTIFACTS["scaler"].transform(X)
    model = ARTIFACTS[MODEL_MAP[chosen]]
    le = ARTIFACTS["label_encoder"]
    pred_idx = model.predict(X)[0]
    pred_label = le.inverse_transform([pred_idx])[0]
    proba = model.predict_proba(X)[0]
    risk, tips = assess_risk(features, pred_label)
    model_acc = round(meta.get("model_results", {}).get(chosen, {}).get("accuracy", 0) * 100, 2)
    return {
        "prediction": pred_label,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(le.classes_, proba)},
        "risk_level": risk,
        "tips": tips,
        "model_used": chosen,
        "model_accuracy": model_acc,
        "feature_importance": meta.get("feature_importance", {}),
        "training_note": (
            f"Trained on {meta.get('training_samples', 1600)} synthetic student samples "
            f"({meta.get('test_samples', 400)} test samples; {model_acc}% test accuracy)."
        ),
    }

@app.route("/api/admin/predict", methods=["POST"])
def api_admin_predict():
    ip = get_client_ip()
    logger.info(f"Admin prediction request from IP {ip}")
    b = request.get_json(silent=True) or {}
    model_name = b.get("model", "logistic_regression")
    features = b.get("features", {})
    try:
        return jsonify(build_prediction_payload(features, model_name=model_name))
    except Exception as e:
        logger.error(f"Prediction error from IP {ip}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/admin/model-metrics")
def api_admin_model_metrics():
    meta    = ARTIFACTS.get("metadata", {})
    results = meta.get("model_results", {})
    summary = []
    for name, data in results.items():
        report = data.get("report", {})
        summary.append({
            "model":     name,
            "accuracy":  round(data["accuracy"] * 100, 2),
            "precision": round(report.get("weighted avg", {}).get("precision", 0) * 100, 2),
            "recall":    round(report.get("weighted avg", {}).get("recall",    0) * 100, 2),
            "f1_score":  round(report.get("weighted avg", {}).get("f1-score",  0) * 100, 2),
        })
    return jsonify({"models": summary, "best_model": meta.get("best_model"),
                    "feature_importance": meta.get("feature_importance", {})})

@app.route("/api/admin/feedback")
def api_admin_feedback():
    return jsonify(DB.get("feedback", []))

@app.route("/api/admin/leaderboard")
def api_admin_leaderboard():
    board = []
    for sid, s in DB["students"].items():
        qa = DB.get("quiz_attempts", {}).get(sid, {})
        board.append({
            "sid": sid, "name": s["name"], "roll_no": s["roll_no"],
            "avatar": s.get("avatar", ""), "xp": qa.get("xp", 0),
            "level": qa.get("level", 1), "streak": qa.get("streak", 0),
            "total_answered": qa.get("total_answered", 0),
            "total_correct":  qa.get("total_correct",  0),
        })
    board.sort(key=lambda x: x["xp"], reverse=True)
    return jsonify(board)

# ── FACULTY API ───────────────────────────────────────────────────────────────
def get_fid():
    return session.get("user_id")

def faculty_student_subjects(fid, sid):
    fac = DB.get("faculty", {}).get(fid, {})
    student = DB.get("students", {}).get(sid, {})

    assigned_subjects = fac.get("subjects", [])
    course_subjects = get_course_subjects(student.get("course"))

    if not isinstance(assigned_subjects, list) or not assigned_subjects:
        return []

    if not isinstance(course_subjects, list):
        return []

    return [
        subject for subject in assigned_subjects
        if subject in course_subjects
    ]

@app.route("/api/faculty/profile")
def api_faculty_profile():
    fid = get_fid()

    u = DB.get("users", {}).get(fid, {})
    fac = DB.get("faculty", {}).get(fid, {})

    return jsonify({
        "id": fid,
        "name": fac.get("name", u.get("name", "")),
        "email": u.get("email", ""),
        "role": "faculty",
        "subjects": fac.get("subjects", [])
    })

@app.route("/api/faculty/stats")
def api_faculty_stats():
    fid = get_fid()
    fac = DB.get("faculty", {}).get(fid, {})
    my_subs = fac.get("subjects", [])

    att_rates = []
    low_att = 0
    relevant_students = 0

    for sid, student in DB["students"].items():
        allowed_subjects = faculty_student_subjects(fid, sid)

        if not allowed_subjects:
            continue

        relevant_students += 1
        attendance = DB["attendance"].get(sid, {})

        for sub in allowed_subjects:
            if sub in attendance and attendance[sub]["total"] > 0:
                rate = (
                    attendance[sub]["present"]
                    / attendance[sub]["total"] * 100
                )

                att_rates.append(rate)

                if rate < 75:
                    low_att += 1

    return jsonify({
        "total_students": relevant_students,
        "my_subjects": len(my_subs),
        "avg_attendance": round(
            sum(att_rates) / len(att_rates), 1
        ) if att_rates else 0,
        "low_attendance_count": low_att,
    })

@app.route("/api/faculty/students")
def api_faculty_students():
    fid = get_fid()
    result = []

    for sid, student in DB["students"].items():
        rel_subs = faculty_student_subjects(fid, sid)

        if not rel_subs:
            continue

        att = DB["attendance"].get(sid, {})
        rates = [
            att[sub]["present"] / att[sub]["total"] * 100
            for sub in rel_subs
            if sub in att and att[sub].get("total", 0) > 0
        ]

        result.append({
            **student,
            "my_subjects": rel_subs,
            "avg_attendance": round(sum(rates) / len(rates), 1)
            if rates else 0
        })
    return jsonify(result)

@app.route("/api/faculty/attendance", methods=["GET"])
def api_faculty_get_attendance():
    fid = get_fid()
    result = {}

    for sid, student in DB["students"].items():
        allowed_subjects = faculty_student_subjects(fid, sid)
        att = DB["attendance"].get(sid, {})

        subject_data = {
            sub: att[sub]
            for sub in allowed_subjects
            if sub in att
        }

        if not subject_data:
            continue

        rates = {
            sub: round(
                data["present"] / data["total"] * 100, 1
            ) if data["total"] > 0 else 0
            for sub, data in subject_data.items()
        }

        result[sid] = {
            "name": student["name"],
            "roll_no": student["roll_no"],
            "avatar": student.get("avatar", ""),
            "subjects": subject_data,
            "rates": rates,
            "overall": round(sum(rates.values()) / len(rates), 1)
            if rates else 0,
        }

    return jsonify(result)

@app.route("/api/faculty/attendance/<sid>", methods=["PUT"])
def api_faculty_mark_attendance(sid):
    if sid not in DB["students"] or sid not in DB["attendance"]:
        return jsonify({"error": "Student not found"}), 404

    fid = get_fid()
    b = request.get_json(silent=True) or {}

    subject = b.get("subject")
    action = b.get("action")
    date_str = b.get("date", str(date.today()))

    allowed_subjects = faculty_student_subjects(fid, sid)

    if subject not in allowed_subjects:
        return jsonify({"error": "Not authorized for this student or subject"}), 403

    if action not in ("present", "absent"):
        return jsonify({"error": "Action must be present or absent"}), 400

    if not isinstance(date_str, str) or not date_str.strip():
        return jsonify({"error": "Invalid date"}), 400

    att = DB["attendance"][sid][subject]
    att["total"] += 1

    if action == "present":
        att["present"] += 1

    att["records"].append({
        "date": date_str,
        "status": action,
        "marked_by": fid
    })

    rate = att["present"] / att["total"] * 100

    if rate < 75:
        DB["notifications"].setdefault(sid, []).append({
            "id": str(uuid.uuid4())[:8],
            "type": "warning",
            "msg": f"Attendance in {subject} is {rate:.1f}% — below 75%!",
            "date": date_str,
            "read": False,
        })

    save_db(DB)

    return jsonify({"success": True, "rate": round(rate, 1)})

@app.route("/api/faculty/attendance/bulk", methods=["POST"])
def api_faculty_bulk_attendance():
    fid = get_fid()
    b = request.get_json(silent=True) or {}

    subject = b.get("subject")
    date_str = b.get("date", str(date.today()))
    records = b.get("records", {})

    fac = DB.get("faculty", {}).get(fid, {})
    if subject not in fac.get("subjects", []):
        return jsonify({"error": "Not authorized for this subject"}), 403

    if not isinstance(date_str, str) or not date_str.strip():
        return jsonify({"error": "Invalid date"}), 400

    if not isinstance(records, dict) or not records:
        return jsonify({"error": "Invalid or empty attendance records"}), 400

    # Validate every record before modifying the database.
    for sid, status in records.items():
        if sid not in DB["students"] or sid not in DB["attendance"]:
            return jsonify({"error": f"Invalid student ID: {sid}"}), 400

        if subject not in faculty_student_subjects(fid, sid):
            return jsonify({"error": f"Not authorized for student: {sid}"}), 403

        if status not in ("present", "absent"):
            return jsonify({"error": f"Invalid attendance status for student: {sid}"}), 400

    updated = 0

    for sid, status in records.items():
        att = DB["attendance"][sid][subject]
        att["total"] += 1

        if status == "present":
            att["present"] += 1

        att["records"].append({
            "date": date_str,
            "status": status,
            "marked_by": fid
        })

        rate = att["present"] / att["total"] * 100

        if rate < 75:
            DB["notifications"].setdefault(sid, []).append({
                "id": str(uuid.uuid4())[:8],
                "type": "warning",
                "msg": f"Attendance in {subject} dropped to {rate:.1f}%",
                "date": date_str,
                "read": False,
            })

        updated += 1

    save_db(DB)

    return jsonify({"success": True, "updated": updated})

@app.route("/api/faculty/marks", methods=["GET"])
def api_faculty_get_marks():
    fid = get_fid()
    result = {}

    for sid, student in DB["students"].items():
        allowed_subjects = faculty_student_subjects(fid, sid)
        marks = DB["marks"].get(sid, {})
        subjects_out = {}

        for sub in allowed_subjects:
            if sub in marks:
                m = marks[sub]
                total = compute_total(m)
                pct = round(total / compute_max() * 100, 1)

                subjects_out[sub] = {
                    **m,
                    "total": total,
                    "max": compute_max(),
                    "percentage": pct,
                    "grade": get_grade(pct)
                }

        if subjects_out:
            result[sid] = {
                "name": student["name"],
                "roll_no": student["roll_no"],
                "avatar": student.get("avatar", ""),
                "course": student.get("course", ""),
                "subjects": subjects_out
            }

    return jsonify(result)

@app.route("/api/faculty/marks/<sid>", methods=["PUT"])
def api_faculty_update_marks(sid):
    if sid not in DB["students"] or sid not in DB["marks"]:
        return jsonify({"error": "Student not found"}), 404

    fid = get_fid()
    b = request.get_json(silent=True)

    if not isinstance(b, dict):
        return jsonify({"error": "Invalid request body"}), 400

    subject = b.get("subject")
    allowed_subjects = faculty_student_subjects(fid, sid)

    if subject not in allowed_subjects:
        return jsonify({"error": "Not authorized for this student or subject"}), 403

    validated_marks, err = validate_marks_payload(b)
    if err:
        return jsonify({"error": err}), 400

    if subject not in DB["marks"][sid]:
        DB["marks"][sid][subject] = make_marks_entry()

    DB["marks"][sid][subject].update(validated_marks)

    m = DB["marks"][sid][subject]
    total = compute_total(m)
    pct = round(total / compute_max() * 100, 1)

    DB["notifications"].setdefault(sid, []).append({
        "id": str(uuid.uuid4())[:8],
        "type": "info",
        "msg": f"Marks updated for {subject}: {total}/{compute_max()} ({get_grade(pct)})",
        "date": str(date.today()),
        "read": False,
    })

    log_audit("faculty_update_marks", sid, f"{subject}: {total}/{compute_max()}")
    save_db(DB)

    return jsonify({"success": True})

@app.route("/api/faculty/marks/bulk", methods=["POST"])
def api_faculty_bulk_marks():
    fid = get_fid()
    b = request.get_json(silent=True)
    if not isinstance(b, dict):
        return jsonify({"error": "Invalid request body"}), 400

    subject = clean_input(b.get("subject", ""))
    entries = b.get("entries", {})
    fac = DB.get("faculty", {}).get(fid, {})
    if subject not in fac.get("subjects", []):
        return jsonify({"error": "Not authorized for this subject"}), 403
    if not isinstance(entries, dict) or not entries:
        return jsonify({"error": "Invalid or empty marks entries"}), 400

    validated_batch = {}
    for sid, scores in entries.items():
        if sid not in DB["students"] or sid not in DB["marks"]:
            return jsonify({"error": f"Invalid student ID: {sid}"}), 400
        if subject not in faculty_student_subjects(fid, sid):
            return jsonify({"error": f"Not authorized for student: {sid}"}), 403
        validated, err = validate_marks_payload(scores)
        if err:
            return jsonify({"error": f"{sid}: {err}"}), 400
        validated_batch[sid] = validated

    for sid, scores in validated_batch.items():
        if subject not in DB["marks"][sid]:
            DB["marks"][sid][subject] = make_marks_entry()
        DB["marks"][sid][subject].update(scores)
        total = compute_total(DB["marks"][sid][subject])
        pct = round(total / compute_max() * 100, 1)
        DB["notifications"].setdefault(sid, []).append({
            "id": str(uuid.uuid4())[:8],
            "type": "info",
            "msg": f"Marks updated for {subject}: {total}/{compute_max()} ({get_grade(pct)})",
            "date": str(date.today()),
            "read": False,
        })

    log_audit("faculty_bulk_marks", subject, f"Updated {len(validated_batch)} students")
    save_db(DB)
    return jsonify({"success": True, "updated": len(validated_batch)})

@app.route("/api/faculty/insights", methods=["GET"])
def api_faculty_insights():
    fid = get_fid()
    fac = DB.get("faculty", {}).get(fid, {})
    my_subs = fac.get("subjects", [])

    subject_stats = {}
    for sub in my_subs:
        subject_stats[sub] = {
            "subject": sub, "students": 0, "marks_sum": 0.0, "passing": 0,
            "att_sum": 0.0, "low_att": 0, "quiz_answered": 0, "quiz_correct": 0,
        }

    student_insights = []
    at_risk = []

    for sid, student in DB["students"].items():
        allowed = faculty_student_subjects(fid, sid)
        if not allowed:
            continue
        snap = compute_student_snapshot(sid)
        qa_sub = DB.get("quiz_attempts", {}).get(sid, {}).get("subject_stats", {})

        for sub in allowed:
            st = subject_stats[sub]
            st["students"] += 1
            m = snap["marks_by_subject"].get(sub)
            a = snap["attendance_by_subject"].get(sub)
            q = qa_sub.get(sub, {})
            if m:
                st["marks_sum"] += m["percentage"]
                if m["percentage"] >= 40:
                    st["passing"] += 1
            if a and a["total"] > 0:
                st["att_sum"] += a["rate"]
                if a["rate"] < 75:
                    st["low_att"] += 1
            st["quiz_answered"] += q.get("answered", 0)
            st["quiz_correct"] += q.get("correct", 0)

            reasons = []
            if a and a["total"] > 0 and a["rate"] < 75:
                reasons.append(f"Attendance {a['rate']}%")
            if m and m["percentage"] < 55:
                reasons.append(f"Marks {m['percentage']}% ({m['grade']})")
            if m and (m["insem2"] - m["insem1"]) <= -3:
                reasons.append(f"Declining internals ({m['insem1']}→{m['insem2']})")

            q_ans = q.get("answered", 0)
            q_acc = round(q.get("correct", 0) / q_ans * 100, 1) if q_ans > 0 else None

            row = {
                "sid": sid, "name": student["name"], "roll_no": student["roll_no"],
                "avatar": student.get("avatar", ""), "course": student.get("course", ""),
                "subject": sub,
                "attendance_pct": a["rate"] if a else 0,
                "attendance_delta": a["delta"] if a else 0,
                "marks_pct": m["percentage"] if m else 0,
                "grade": m["grade"] if m else "—",
                "insem1": m["insem1"] if m else 0,
                "insem2": m["insem2"] if m else 0,
                "internal_delta": (m["insem2"] - m["insem1"]) if m else 0,
                "quiz_accuracy": q_acc,
                "reasons": reasons,
                "risk": "High" if len(reasons) >= 2 else ("Medium" if reasons else "Low"),
            }
            student_insights.append(row)
            if reasons:
                at_risk.append(row)

    subject_analytics = []
    for sub, d in subject_stats.items():
        n = d["students"]
        qa = d["quiz_answered"]
        subject_analytics.append({
            "subject": sub,
            "students": n,
            "avg_marks": round(d["marks_sum"] / n, 1) if n else 0,
            "pass_rate": round(d["passing"] / n * 100, 1) if n else 0,
            "avg_attendance": round(d["att_sum"] / n, 1) if n else 0,
            "low_attendance_count": d["low_att"],
            "quiz_accuracy": round(d["quiz_correct"] / qa * 100, 1) if qa > 0 else None,
            "quiz_attempts": qa,
        })

    notes = [
        n for n in DB.get("intervention_notes", [])
        if n.get("subject") in my_subs or n.get("faculty_id") == fid
    ]

    return jsonify({
        "subject_analytics": subject_analytics,
        "at_risk_students": sorted(at_risk, key=lambda x: (0 if x["risk"] == "High" else 1, x["marks_pct"])),
        "student_insights": student_insights,
        "interventions": notes[:50],
    })

@app.route("/api/faculty/interventions", methods=["GET"])
def api_faculty_get_interventions():
    fid = get_fid()
    fac = DB.get("faculty", {}).get(fid, {})
    my_subs = set(fac.get("subjects", []))
    notes = [
        n for n in DB.get("intervention_notes", [])
        if n.get("subject") in my_subs or n.get("faculty_id") == fid
    ]
    return jsonify(notes[:50])

@app.route("/api/faculty/interventions", methods=["POST"])
def api_faculty_add_intervention():
    fid = get_fid()
    b = request.get_json(silent=True) or {}
    sid = clean_input(b.get("sid", ""))
    subject = clean_input(b.get("subject", ""))
    note_text = clean_input(b.get("note", ""))
    notify_student = bool(b.get("notify_student", True))
    if sid not in DB["students"]:
        return jsonify({"error": "Student not found"}), 404
    if subject not in faculty_student_subjects(fid, sid):
        return jsonify({"error": "Not authorized for this student or subject"}), 403
    if not note_text:
        return jsonify({"error": "Intervention note cannot be empty"}), 400

    u = current_user()
    entry = {
        "id": str(uuid.uuid4())[:8],
        "sid": sid,
        "student_name": DB["students"][sid]["name"],
        "roll_no": DB["students"][sid]["roll_no"],
        "subject": subject,
        "note": note_text,
        "faculty_id": fid,
        "faculty_name": u.get("name", "Faculty") if u else "Faculty",
        "date": str(date.today()),
    }
    DB.setdefault("intervention_notes", []).insert(0, entry)
    if notify_student:
        DB["notifications"].setdefault(sid, []).append({
            "id": str(uuid.uuid4())[:8],
            "type": "warning",
            "msg": f"Faculty note ({subject}): {note_text}",
            "date": str(date.today()),
            "read": False,
        })
    log_audit("add_intervention", sid, f"{subject}: {note_text[:60]}")
    save_db(DB)
    return jsonify({"success": True, "entry": entry})

@app.route("/api/faculty/announcements", methods=["GET"])
def api_faculty_get_announcements():
    return jsonify(DB.get("announcements", []))

@app.route("/api/faculty/announcements", methods=["POST"])
def api_faculty_add_announcement():
    fid = get_fid()
    fac = DB.get("faculty", {}).get(fid, {})
    u = current_user()
    b = {k: clean_input(v) for k, v in (request.get_json(silent=True) or {}).items()}
    if not b.get("title") or not b.get("body"):
        return jsonify({"error": "Title and message are required"}), 400
    priority = b.get("priority", "medium")
    if priority not in ("low", "medium", "high"):
        priority = "medium"
    subject = b.get("subject", "")
    if subject and subject not in fac.get("subjects", []) and (not u or u.get("role") != "admin"):
        return jsonify({"error": "Not authorized for this subject"}), 403

    ann = {
        "id": str(uuid.uuid4())[:8],
        "title": b["title"],
        "body": b["body"],
        "priority": priority,
        "subject": subject,
        "date": str(date.today()),
        "by": u["name"] if u else "Faculty",
    }
    DB.setdefault("announcements", []).insert(0, ann)
    for sid in DB["students"]:
        if not subject or subject in faculty_student_subjects(fid, sid) or (u and u.get("role") == "admin"):
            DB["notifications"].setdefault(sid, []).append({
                "id": str(uuid.uuid4())[:8],
                "type": "info",
                "msg": f"New ({subject or 'General'}): {ann['title']}",
                "date": str(date.today()),
                "read": False,
            })
    log_audit("faculty_announcement", ann["id"], ann["title"])
    save_db(DB)
    return jsonify({"success": True, "id": ann["id"]})

# ── STUDENT API ───────────────────────────────────────────────────────────────
def get_sid():
    return session.get("user_id")

@app.route("/api/student/profile", methods=["GET"])
def api_student_profile():
    sid = get_sid()
    if not sid or sid not in DB["students"]:
        return jsonify({"error": "Not found"}), 404
    return jsonify(DB["students"][sid])

@app.route("/api/student/profile", methods=["PUT"])
def api_student_update_profile():
    sid = get_sid()
    if not sid or sid not in DB["students"]:
        return jsonify({"error": "Unauthorized"}), 401
    b = request.get_json(silent=True) or {}
    if not isinstance(b, dict):
        return jsonify({"error": "Invalid request body"}), 400
    for k in ["phone", "address", "guardian", "guardian_phone"]:
        if k in b:
            DB["students"][sid][k] = clean_input(str(b[k]))[:120]
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/student/attendance")
def api_student_attendance():
    sid = get_sid()
    att = DB["attendance"].get(sid, {})
    result = {}
    for sub, d in att.items():
        rate = round(d["present"] / d["total"] * 100, 1) if d["total"] > 0 else 0
        result[sub] = {**d, "rate": rate, "status": "Safe" if rate >= 75 else "Low"}
    return jsonify(result)

@app.route("/api/student/marks")
def api_student_marks():
    sid = get_sid()
    marks = DB["marks"].get(sid, {})
    result = {}
    for sub, m in marks.items():
        norm = normalize_mark_entry(m)
        total = compute_total(norm)
        pct = round(total / compute_max() * 100, 1)
        result[sub] = {**norm, "total": total, "max": compute_max(), "percentage": pct, "grade": get_grade(pct)}
    return jsonify(result)

@app.route("/api/student/fees")
def api_student_fees():
    sid  = get_sid()
    fee  = DB["fees"].get(sid, {})
    due  = fee.get("total_due", 0)
    paid = fee.get("paid", 0)
    return jsonify({
        "total_due": due, "paid": paid, "balance": due - paid,
        "status": "Paid" if paid >= due else ("Partial" if paid > 0 else "Unpaid"),
        "transactions": fee.get("transactions", []),
    })

@app.route("/api/student/notifications")
def api_student_notifications():
    sid    = get_sid()
    notifs = DB["notifications"].get(sid, [])
    return jsonify(sorted(notifs, key=lambda x: x["date"], reverse=True))

@app.route("/api/student/notifications/<nid>/read", methods=["PUT"])
def api_student_mark_read(nid):
    sid = get_sid()
    for n in DB["notifications"].get(sid, []):
        if n["id"] == nid:
            n["read"] = True
    save_db(DB)
    return jsonify({"success": True})

@app.route("/api/student/announcements")
def api_student_announcements():
    return jsonify(DB["announcements"])

@app.route("/api/student/timetable")
def api_student_timetable():
    return jsonify(DB.get("timetable", {}).get(get_sid(), {}))

@app.route("/api/student/materials")
def api_student_materials():
    return jsonify(DB.get("study_materials", []))

@app.route("/api/student/feedback", methods=["POST"])
def api_student_feedback():
    sid = get_sid()
    b = {k: clean_input(v) for k, v in (request.get_json(silent=True) or {}).items()}
    subject = str(b.get("subject", "")).strip()
    comment = str(b.get("comment", "")).strip()
    if not subject or not comment:
        return jsonify({"error": "Subject and comment are required"}), 400
    try:
        rating = max(1, min(5, int(b.get("rating", 5))))
    except (ValueError, TypeError):
        rating = 5
    st = DB["students"].get(sid, {})
    fb = {
        "id": str(uuid.uuid4())[:8], "sid": sid,
        "name": st.get("name", ""), "roll_no": st.get("roll_no", ""),
        "subject": subject[:80], "rating": rating,
        "comment": comment[:600], "date": str(date.today()),
    }
    DB.setdefault("feedback", []).insert(0, fb)
    save_db(DB)
    return jsonify({"success": True})

DEFAULT_STUDY_PROFILE = {
    "study_hours_per_day": 3.5,
    "assignments_completed": 80,
    "sleep_hours": 7.0,
    "extracurricular_activities": 1,
    "parental_education": 2,
    "internet_access": 1,
    "tutoring_sessions": 2,
    "stress_level": 5,
    "motivation_score": 7,
    "part_time_job": 0,
}

@app.route("/api/student/study-profile", methods=["GET"])
def api_student_get_study_profile():
    sid = get_sid()
    if not sid or sid not in DB["students"]:
        return jsonify({"error": "Not found"}), 404
    saved = DB["students"][sid].get("study_profile")
    return jsonify({
        "profile": {**DEFAULT_STUDY_PROFILE, **(saved or {})},
        "is_customized": bool(saved),
    })

@app.route("/api/student/study-profile", methods=["PUT"])
def api_student_save_study_profile():
    sid = get_sid()
    if not sid or sid not in DB["students"]:
        return jsonify({"error": "Not found"}), 404
    b = request.get_json(silent=True)
    if not isinstance(b, dict):
        return jsonify({"error": "Invalid request body"}), 400
    bounds = {
        "study_hours_per_day": (0.0, 12.0),
        "assignments_completed": (0.0, 100.0),
        "sleep_hours": (3.0, 12.0),
        "extracurricular_activities": (0, 5),
        "parental_education": (0, 3),
        "internet_access": (0, 1),
        "tutoring_sessions": (0, 10),
        "stress_level": (1, 10),
        "motivation_score": (1, 10),
        "part_time_job": (0, 1),
    }
    profile = {**DEFAULT_STUDY_PROFILE, **DB["students"][sid].get("study_profile", {})}
    for key, (lo, hi) in bounds.items():
        if key in b:
            try:
                val = float(b[key])
            except (ValueError, TypeError):
                return jsonify({"error": f"Invalid numeric value for {key}"}), 400
            clamped = max(lo, min(hi, val))
            profile[key] = int(round(clamped)) if isinstance(lo, int) and isinstance(hi, int) else round(clamped, 1)
    DB["students"][sid]["study_profile"] = profile
    save_db(DB)
    return jsonify({"success": True, "profile": profile})

@app.route("/api/student/performance")
def api_student_performance():
    sid = get_sid()
    if not sid or sid not in DB["students"]:
        return jsonify({"error": "Not found"}), 404
    snap = compute_student_snapshot(sid)
    saved_profile = DB["students"][sid].get("study_profile")
    profile = {**DEFAULT_STUDY_PROFILE, **(saved_profile or {})}
    features = {
        **profile,
        "attendance_rate": snap["avg_attendance"],
        "previous_gpa": min(snap["gpa"], 4.0),
    }
    req_model = request.args.get("model")
    try:
        pred_payload = build_prediction_payload(features, model_name=req_model)
        meta = ARTIFACTS.get("metadata", {})
        imp = meta.get("feature_importance", {})
        top_factors = sorted(
            [
                {
                    "feature": k,
                    "importance": round(float(v) * 100, 1),
                    "value": features.get(k),
                    "source": "measured" if k in ("attendance_rate", "previous_gpa") else ("self_reported" if saved_profile else "baseline_default"),
                }
                for k, v in imp.items()
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
        return jsonify({
            **pred_payload,
            "avg_attendance": snap["avg_attendance"],
            "avg_percentage": snap["avg_percentage"],
            "gpa": snap["gpa"],
            "internal_delta": snap["internal_delta"],
            "stage_trend": snap["stage_trend"],
            "weak_subjects": snap["weak_subjects"],
            "quiz_summary": snap["quiz_summary"],
            "factors_used": features,
            "is_profile_customized": bool(saved_profile),
            "top_factors": top_factors[:8],
        })
    except Exception as e:
        logger.error(f"Student performance prediction error: {e}")
        return jsonify({
            "prediction": "N/A", "avg_attendance": snap["avg_attendance"],
            "avg_percentage": snap["avg_percentage"], "gpa": snap["gpa"],
            "stage_trend": snap["stage_trend"], "weak_subjects": snap["weak_subjects"],
            "quiz_summary": snap["quiz_summary"], "risk_level": "Medium", "tips": [],
        })

# ── QUIZ API ──────────────────────────────────────────────────────────────────
def _build_quiz_recommendations(sid):
    snap = compute_student_snapshot(sid)
    student = snap["student"]
    subs = get_course_subjects(student.get("course")) or list(QUIZ_BANK.keys())
    qa_subs = DB.get("quiz_attempts", {}).get(sid, {}).get("subject_stats", {})
    materials = DB.get("study_materials", [])
    recs = []
    for sub in subs:
        m = snap["marks_by_subject"].get(sub, {})
        a = snap["attendance_by_subject"].get(sub, {})
        q = qa_subs.get(sub, {})
        m_pct = m.get("percentage")
        a_pct = a.get("rate")
        q_ans = q.get("answered", 0)
        q_acc = round(q.get("correct", 0) / q_ans * 100, 1) if q_ans > 0 else None

        priority_score = 0
        reasons = []
        if m_pct is not None and m_pct < 65:
            priority_score += (65 - m_pct)
            reasons.append(f"Marks at {m_pct}% ({m.get('grade', '')})")
        if q_acc is None:
            priority_score += 18
            reasons.append("No quiz practice logged yet")
        elif q_acc < 70:
            priority_score += (70 - q_acc) * 0.8
            reasons.append(f"Quiz accuracy {q_acc}%")
        if a_pct is not None and a_pct < 75:
            priority_score += 15
            reasons.append(f"Attendance {a_pct}%")
        if not reasons:
            reasons.append("Maintain mastery with periodic review")

        recs.append({
            "subject": sub,
            "priority_score": round(priority_score, 1),
            "priority": "High" if priority_score >= 25 else ("Medium" if priority_score >= 12 else "Maintain"),
            "marks_pct": m_pct,
            "attendance_pct": a_pct,
            "quiz_accuracy": q_acc,
            "quiz_answered": q_ans,
            "has_quiz_bank": sub in QUIZ_BANK,
            "reasons": reasons,
            "materials": [mat for mat in materials if mat.get("subject") == sub][:2],
        })
    recs.sort(key=lambda x: x["priority_score"], reverse=True)
    return recs

@app.route("/api/student/quiz/recommendations")
def api_student_quiz_recommendations():
    sid = get_sid()
    if not sid or sid not in DB["students"]:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify({"recommendations": _build_quiz_recommendations(sid)})

@app.route("/api/student/quiz/question")
def api_quiz_question():
    sid = get_sid()
    if not sid:
        return jsonify({"error": "Unauthorized"}), 401
    s       = DB["students"].get(sid, {})
    course  = s.get("course", "B.Tech CS")
    subs    = get_course_subjects(course) or ["General"]
    subject = request.args.get("subject", "")
    recommended = request.args.get("recommended", "") == "1"

    pool = []
    if subject and subject in QUIZ_BANK:
        pool = [(subject, q) for q in QUIZ_BANK[subject]]
    elif recommended:
        recs = _build_quiz_recommendations(sid)
        for rec in recs:
            if rec["subject"] in QUIZ_BANK and rec["priority"] in ("High", "Medium"):
                pool.extend((rec["subject"], q) for q in QUIZ_BANK[rec["subject"]])
                if len(pool) >= 6:
                    break
    if not pool:
        for sub in subs:
            if sub in QUIZ_BANK:
                pool.extend((sub, q) for q in QUIZ_BANK[sub])
        if not pool:
            pool = [("General", q) for q in QUIZ_BANK["General"]]

    q_subject, q = random.choice(pool)
    return jsonify({
        "question": q["q"], "options": q["opts"],
        "subject": q_subject, "mode": subject or ("Recommended" if recommended else "Mixed"),
        "total_options": len(q["opts"]),
    })

@app.route("/api/student/quiz/answer", methods=["POST"])
def api_quiz_answer():
    sid = get_sid()
    if not sid:
        return jsonify({"error": "Unauthorized"}), 401
    b             = request.get_json(silent=True) or {}
    question_text = b.get("question", "")
    try:
        answer_idx = int(b.get("answer", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid answer index"}), 400
    subject       = b.get("subject", "General")
    correct_idx   = None
    explanation   = ""
    resolved_sub  = subject
    for bank_sub, sub_qs in QUIZ_BANK.items():
        for q in sub_qs:
            if q["q"] == question_text:
                correct_idx = q["ans"]
                explanation = q.get("exp", "")
                resolved_sub = bank_sub
                break
        if correct_idx is not None:
            break
    if correct_idx is None:
        return jsonify({"error": "Question not found"}), 404

    is_correct = (answer_idx == correct_idx)
    qa = DB.setdefault("quiz_attempts", {}).setdefault(sid, {
        "total_answered": 0, "total_correct": 0, "streak": 0,
        "xp": 0, "level": 1, "badges": [], "subject_stats": {},
    })
    qa["total_answered"] = qa.get("total_answered", 0) + 1
    xp_gain = 2
    if is_correct:
        qa["total_correct"] = qa.get("total_correct", 0) + 1
        qa["streak"]        = qa.get("streak", 0) + 1
        xp_gain = 10 + (10 if qa["streak"] >= 5 else 0) + (10 if qa["streak"] >= 10 else 0)
        qa["xp"] = qa.get("xp", 0) + xp_gain
    else:
        qa["streak"] = 0
        qa["xp"]     = qa.get("xp", 0) + xp_gain
    qa["level"] = 1 + qa.get("xp", 0) // 200
    sub_stats = qa.setdefault("subject_stats", {}).setdefault(resolved_sub, {"answered": 0, "correct": 0})
    sub_stats["answered"] += 1
    if is_correct:
        sub_stats["correct"] += 1

    history = qa.setdefault("recent_history", [])
    history.insert(0, {
        "subject": resolved_sub,
        "question": question_text,
        "correct": is_correct,
        "xp": xp_gain,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    if len(history) > 20:
        del history[20:]

    badges_earned = []
    existing      = qa.setdefault("badges", [])
    for threshold, bid, bname, bicon in [(10, "first_10", "Getting Started", "🎯"),
                                          (25, "silver_25", "Silver Scholar",  "🥈"),
                                          (50, "gold_50",   "Gold Master",     "🥇")]:
        if qa["total_correct"] >= threshold and bid not in existing:
            existing.append(bid)
            badges_earned.append({"id": bid, "name": bname, "icon": bicon})
    if qa.get("streak", 0) >= 5 and "streak_5" not in existing:
        existing.append("streak_5")
        badges_earned.append({"id": "streak_5", "name": "On Fire!", "icon": "🔥"})
    if qa.get("streak", 0) >= 10 and "streak_10" not in existing:
        existing.append("streak_10")
        badges_earned.append({"id": "streak_10", "name": "Unstoppable", "icon": "⚡"})
    DB.setdefault("leaderboard", {})[sid] = {
        "name":   DB["students"].get(sid, {}).get("name", ""),
        "avatar": DB["students"].get(sid, {}).get("avatar", ""),
        "xp":     qa.get("xp", 0),
        "level":  qa.get("level", 1),
    }
    save_db(DB)
    return jsonify({
        "correct":        is_correct,
        "correct_answer": correct_idx,
        "explanation":    explanation,
        "subject":        resolved_sub,
        "xp_gained":      xp_gain,
        "total_xp":       qa.get("xp", 0),
        "streak":         qa.get("streak", 0),
        "level":          qa.get("level", 1),
        "badges_earned":  badges_earned,
    })

@app.route("/api/student/quiz/stats")
def api_quiz_stats():
    sid = get_sid()
    if not sid:
        return jsonify({}), 401
    qa    = DB.get("quiz_attempts", {}).get(sid, {})
    s     = DB["students"].get(sid, {})
    board = sorted(
        [(k, DB.get("quiz_attempts", {}).get(k, {}).get("xp", 0)) for k in DB["students"]],
        key=lambda x: x[1],
        reverse=True,
    )
    rank  = next((i + 1 for i, (k, _) in enumerate(board) if k == sid), "-")
    course_subs = get_course_subjects(s.get("course", "B.Tech CS"))
    available = [sub for sub in course_subs if sub in QUIZ_BANK]
    for k in QUIZ_BANK:
        if k not in available:
            available.append(k)
    return jsonify({
        "total_answered":     qa.get("total_answered", 0),
        "total_correct":      qa.get("total_correct",  0),
        "streak":             qa.get("streak",  0),
        "xp":                 qa.get("xp",      0),
        "level":              qa.get("level",   1),
        "badges":             qa.get("badges",  []),
        "subject_stats":      qa.get("subject_stats", {}),
        "recent_history":     qa.get("recent_history", []),
        "leaderboard_rank":   rank,
        "available_subjects": available,
        "recommendations":    _build_quiz_recommendations(sid),
    })

@app.route("/api/student/leaderboard")
def api_student_leaderboard():
    board = []
    for sid, s in DB["students"].items():
        qa = DB.get("quiz_attempts", {}).get(sid, {})
        board.append({
            "sid":            sid,
            "name":           s["name"],
            "avatar":         s.get("avatar", ""),
            "xp":             qa.get("xp",             0),
            "level":          qa.get("level",          1),
            "streak":         qa.get("streak",         0),
            "total_answered": qa.get("total_answered", 0),
            "total_correct":  qa.get("total_correct",  0),
        })
    board.sort(key=lambda x: x["xp"], reverse=True)
    return jsonify(board[:20])

# ── Risk assessment ───────────────────────────────────────────────────────────
def assess_risk(features, prediction):
    risk = {"Excellent": "Low", "Good": "Low", "Average": "Medium", "Poor": "High"}.get(prediction, "Medium")
    tips = []
    if float(features.get("study_hours_per_day",   0)) < 3:  tips.append("Increase study hours to at least 3–4 hours per day.")
    if float(features.get("attendance_rate",        0)) < 75: tips.append("Improve attendance above 75% to stay on track.")
    if float(features.get("stress_level",           5)) > 7:  tips.append("High stress detected — consider mindfulness or counseling.")
    if float(features.get("sleep_hours",            7)) < 6:  tips.append("Sleep at least 7–8 hours for better cognitive performance.")
    if float(features.get("assignments_completed",  0)) < 70: tips.append("Complete more assignments to strengthen your grade base.")
    if float(features.get("motivation_score",       5)) < 5:  tips.append("Set short-term goals to boost motivation.")
    if not tips:
        tips.append("Great performance! Keep up the consistency.")
    return risk, tips

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("EduPredict Enhanced - Server fully started on port 5000")
    print("EduPredict Enhanced - Starting...")
    print("Admin:   admin@edupredict.edu / admin123")
    print("Faculty: anitha@edupredict.edu / faculty123")
    print("Student: aisha@student.edu / student123")
    print("URL:     http://localhost:5000")
    print("Logs:    backend/app.log")
    app.run(debug=True, host="0.0.0.0", port=5000)
