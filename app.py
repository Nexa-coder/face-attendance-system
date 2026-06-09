from flask import Flask, render_template, request, redirect, url_for, jsonify, Response
import cv2
import face_recognition
import numpy as np
import sqlite3
import os
import base64
import json
from datetime import date, datetime
import pickle

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'database', 'attendance.db')
FACE_DATA_PATH = os.path.join(BASE_DIR, 'face_data')

# ── DB setup ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(FACE_DATA_PATH, exist_ok=True)
    conn = get_db()
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS students (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no  TEXT UNIQUE NOT NULL,
            name     TEXT NOT NULL,
            branch   TEXT NOT NULL,
            year     TEXT NOT NULL,
            created  TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS attendance (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            date       TEXT NOT NULL,
            time       TEXT NOT NULL,
            status     TEXT DEFAULT "Present",
            FOREIGN KEY(student_id) REFERENCES students(id),
            UNIQUE(student_id, date)
        );
    ''')
    conn.commit()
    conn.close()

# ── Face helpers ───────────────────────────────────────────────────────────────
def load_known_faces():
    known_encodings, known_ids = [], []
    conn = get_db()
    students = conn.execute("SELECT id, roll_no FROM students").fetchall()
    conn.close()
    for s in students:
        path = os.path.join(FACE_DATA_PATH, f"{s['roll_no']}.pkl")
        if os.path.exists(path):
            with open(path, 'rb') as f:
                enc = pickle.load(f)
            known_encodings.append(enc)
            known_ids.append(s['id'])
    return known_encodings, known_ids

def decode_image(data_url):
    header, encoded = data_url.split(',', 1)
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    conn = get_db()
    total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    today_str = date.today().isoformat()
    today_present = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE date=?", (today_str,)
    ).fetchone()[0]
    recent = conn.execute('''
        SELECT s.name, s.roll_no, a.date, a.time, a.status
        FROM attendance a JOIN students s ON a.student_id=s.id
        ORDER BY a.date DESC, a.time DESC LIMIT 10
    ''').fetchall()
    conn.close()
    return render_template('index.html',
        total_students=total_students,
        today_present=today_present,
        recent=recent,
        today=today_str)

@app.route('/register', methods=['GET'])
def register_page():
    return render_template('register.html')

@app.route('/register', methods=['POST'])
def register_student():
    data = request.get_json()
    roll_no  = data.get('roll_no', '').strip()
    name     = data.get('name', '').strip()
    branch   = data.get('branch', '').strip()
    year     = data.get('year', '').strip()
    image_b64 = data.get('image')

    if not all([roll_no, name, branch, year, image_b64]):
        return jsonify({'success': False, 'message': 'All fields are required.'})

    img = decode_image(image_b64)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb)
    if not locs:
        return jsonify({'success': False, 'message': 'No face detected. Please try again.'})

    encoding = face_recognition.face_encodings(rgb, locs)[0]

    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO students (roll_no, name, branch, year) VALUES (?,?,?,?)",
            (roll_no, name, branch, year)
        )
        conn.commit()
        conn.close()
    except sqlite3.IntegrityError:
        return jsonify({'success': False, 'message': f'Roll No {roll_no} already registered.'})

    enc_path = os.path.join(FACE_DATA_PATH, f"{roll_no}.pkl")
    with open(enc_path, 'wb') as f:
        pickle.dump(encoding, f)

    return jsonify({'success': True, 'message': f'{name} registered successfully!'})

@app.route('/attendance')
def attendance_page():
    return render_template('attendance.html')

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    data = request.get_json()
    image_b64 = data.get('image')
    if not image_b64:
        return jsonify({'success': False, 'message': 'No image received.'})

    img = decode_image(image_b64)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb)

    if not locs:
        return jsonify({'success': False, 'message': 'No face detected.'})

    encodings = face_recognition.face_encodings(rgb, locs)
    known_encodings, known_ids = load_known_faces()

    if not known_encodings:
        return jsonify({'success': False, 'message': 'No students registered yet.'})

    results = []
    for enc in encodings:
        distances = face_recognition.face_distance(known_encodings, enc)
        best_idx  = np.argmin(distances)
        if distances[best_idx] < 0.5:
            student_id = known_ids[best_idx]
            conn = get_db()
            student = conn.execute(
                "SELECT * FROM students WHERE id=?", (student_id,)
            ).fetchone()
            today_str = date.today().isoformat()
            now_str   = datetime.now().strftime('%H:%M:%S')
            try:
                conn.execute(
                    "INSERT INTO attendance (student_id, date, time) VALUES (?,?,?)",
                    (student_id, today_str, now_str)
                )
                conn.commit()
                msg = f"✅ Attendance marked for {student['name']} ({student['roll_no']})"
            except sqlite3.IntegrityError:
                msg = f"ℹ️ Already marked for {student['name']} today"
            conn.close()
            results.append({'name': student['name'], 'roll_no': student['roll_no'], 'message': msg})
        else:
            results.append({'name': 'Unknown', 'roll_no': '-', 'message': '❌ Face not recognized'})

    return jsonify({'success': True, 'results': results})

@app.route('/reports')
def reports_page():
    conn = get_db()
    students = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
    conn.close()
    return render_template('reports.html', students=students)

@app.route('/reports/data')
def reports_data():
    roll_no    = request.args.get('roll_no', '')
    date_from  = request.args.get('date_from', '')
    date_to    = request.args.get('date_to', '')

    query = '''
        SELECT s.name, s.roll_no, s.branch, s.year, a.date, a.time, a.status
        FROM attendance a JOIN students s ON a.student_id=s.id WHERE 1=1
    '''
    params = []
    if roll_no:
        query += " AND s.roll_no=?"
        params.append(roll_no)
    if date_from:
        query += " AND a.date>=?"
        params.append(date_from)
    if date_to:
        query += " AND a.date<=?"
        params.append(date_to)
    query += " ORDER BY a.date DESC, a.time DESC"

    conn = get_db()
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route('/students')
def students_page():
    conn = get_db()
    students = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
    conn.close()
    return render_template('students.html', students=students)

@app.route('/delete_student/<int:sid>', methods=['POST'])
def delete_student(sid):
    conn = get_db()
    student = conn.execute("SELECT * FROM students WHERE id=?", (sid,)).fetchone()
    if student:
        enc_path = os.path.join(FACE_DATA_PATH, f"{student['roll_no']}.pkl")
        if os.path.exists(enc_path):
            os.remove(enc_path)
        conn.execute("DELETE FROM attendance WHERE student_id=?", (sid,))
        conn.execute("DELETE FROM students WHERE id=?", (sid,))
        conn.commit()
    conn.close()
    return redirect(url_for('students_page'))

if __name__ == '__main__':
    init_db()
    app.run(debug=True)