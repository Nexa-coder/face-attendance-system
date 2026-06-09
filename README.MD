# 🎓 Face Recognition Attendance System
### BCA Final Year Project

---

## 📁 Project Structure
```
attendance_system/
├── app.py                  ← Main Flask application
├── requirements.txt        ← Python dependencies
├── database/
│   └── attendance.db       ← SQLite DB (auto-created)
├── face_data/              ← Stored face encodings (.pkl files)
└── templates/
    ├── base.html           ← Sidebar layout
    ├── index.html          ← Dashboard
    ├── register.html       ← Register student
    ├── attendance.html     ← Mark attendance
    ├── reports.html        ← View reports
    └── students.html       ← Student list
```

---

## ⚙️ Installation (Step by Step)

### Step 1 — Install Python
Download Python 3.10+ from https://python.org

### Step 2 — Install dependencies
Open terminal/CMD in the project folder and run:

```bash
pip install -r requirements.txt
```

> ⚠️ `face_recognition` requires `cmake` and `dlib`.
> On Windows, first run:
> ```
> pip install cmake
> pip install dlib
> ```
> On Ubuntu/Linux:
> ```
> sudo apt install cmake libopenblas-dev
> ```

### Step 3 — Run the app
```bash
python app.py
```

### Step 4 — Open in browser
```
http://127.0.0.1:5000
```

---

## 🚀 Features
| Module             | Description                                      |
|--------------------|--------------------------------------------------|
| Dashboard          | Stats: total students, today's attendance        |
| Register Student   | Webcam face capture + form → stored in DB        |
| Mark Attendance    | Live scanning every 3 sec, auto-marks present    |
| Reports            | Filter by student/date, export to CSV            |
| Students List      | View & delete registered students               |

---

## 🛠️ Technologies Used
- **Python 3.10+** — Backend logic
- **Flask** — Web framework
- **face_recognition** — Face detection & matching (dlib)
- **OpenCV** — Image processing
- **SQLite** — Database (no setup needed)
- **Bootstrap 5** — Frontend UI
- **HTML/CSS/JavaScript** — Browser interface

---

## 📝 Viva Questions & Answers

**Q: Why did you use face_recognition library?**
A: It uses dlib's deep learning model with 128-d face embeddings for accurate recognition.

**Q: How does the system handle unknown faces?**
A: It uses Euclidean distance between encodings. If distance > 0.5, the face is marked "Unknown".

**Q: What is the database used?**
A: SQLite — a lightweight, file-based relational database, ideal for local projects.

**Q: How are face encodings stored?**
A: As pickle (.pkl) files on disk, one per student, linked by roll number.

**Q: Can one student mark attendance twice?**
A: No. The attendance table has a UNIQUE constraint on (student_id, date).