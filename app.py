
"""
AI-Powered Exam Evaluation System — Web Application
Flask server with authentication, student & teacher dashboards.
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash
import psycopg2
from psycopg2.extras import RealDictCursor
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
import os
from app_db_config import DB_CONFIG

app = Flask(__name__)
app.secret_key = "exam_eval_secret_key_2026"


# ──────────────────────────── Helpers ────────────────────────────

def get_db():
    """Get a database connection with dict cursor."""
    conn = psycopg2.connect(**DB_CONFIG)
    return conn


def login_required(role):
    """Decorator to protect routes by role ('student' or 'teacher')."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session or session.get('role') != role:
                flash("Please log in to access this page.", "warning")
                return redirect(url_for('login'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ──────────────────────────── Public Routes ────────────────────────────

@app.route('/')
def index():
    """Landing page."""
    return render_template('index.html')
 

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login for both students and teachers."""
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        role = request.form.get('role', 'student')

        if not email or not password:
            flash("Please fill in all fields.", "error")
            return render_template('login.html', role=role)

        conn = get_db()
        cur = conn.cursor(cursor_factory=RealDictCursor)

        try:
            if role == 'teacher':
                cur.execute("SELECT id, tno, name, email, password FROM teacher WHERE email = %s", (email,))
                user = cur.fetchone()
                if user and check_password_hash(user['password'], password):
                    session['user_id'] = user['id']
                    session['user_code'] = user['tno']
                    session['user_name'] = user['name']
                    session['role'] = 'teacher'
                    return redirect(url_for('teacher_dashboard'))
                else:
                    flash("Invalid email or password.", "error")
            else:
                cur.execute("SELECT id, rrn, name, email, password FROM student WHERE email = %s", (email,))
                user = cur.fetchone()
                if user and check_password_hash(user['password'], password):
                    session['user_id'] = user['id']
                    session['user_code'] = user['rrn']
                    session['user_name'] = user['name']
                    session['role'] = 'student'
                    return redirect(url_for('student_dashboard'))
                else:
                    flash("Invalid email or password.", "error")
        except Exception as e:
            flash(f"Login error: {e}", "error")
        finally:
            conn.close()

    role = request.args.get('role', 'student')
    return render_template('login.html', role=role)


@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    """Forgot password for both students and teachers."""
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        user_code = request.form.get('user_code', '').strip()
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')
        role = request.form.get('role', 'student')

        if not all([email, user_code, new_password, confirm_password]):
            flash("Please fill in all fields.", "error")
            return render_template('forgot_password.html', role=role)

        if new_password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template('forgot_password.html', role=role)

        if len(new_password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template('forgot_password.html', role=role)

        conn = get_db()
        cur = conn.cursor(cursor_factory=RealDictCursor)

        try:
            if role == 'teacher':
                cur.execute("SELECT id FROM teacher WHERE email = %s AND tno = %s", (email, user_code))
                user = cur.fetchone()
                if user:
                    hashed_pw = generate_password_hash(new_password)
                    cur.execute("UPDATE teacher SET password = %s WHERE id = %s", (hashed_pw, user['id']))
                    conn.commit()
                    flash("Password reset successful! Please log in.", "success")
                    return redirect(url_for('login', role=role))
                else:
                    flash("Invalid email or Teacher No.", "error")
            else:
                cur.execute("SELECT id FROM student WHERE email = %s AND rrn = %s", (email, user_code))
                user = cur.fetchone()
                if user:
                    hashed_pw = generate_password_hash(new_password)
                    cur.execute("UPDATE student SET password = %s WHERE id = %s", (hashed_pw, user['id']))
                    conn.commit()
                    flash("Password reset successful! Please log in.", "success")
                    return redirect(url_for('login', role=role))
                else:
                    flash("Invalid email or Register No.", "error")
        except Exception as e:
            conn.rollback()
            flash(f"Error: {e}", "error")
        finally:
            conn.close()

    role = request.args.get('role', 'student')
    return render_template('forgot_password.html', role=role)


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Registration for both students and teachers."""
    conn = get_db()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    # Fetch courses for teacher registration dropdown
    courses = []
    try:
        cur.execute("SELECT c_id, course_name FROM course ORDER BY course_name")
        courses = cur.fetchall()
    except:
        pass

    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        role = request.form.get('role', 'student')
        user_code = request.form.get('user_code', '').strip()  # RRN for student, TNO for teacher

        # Validation
        if not all([name, email, password, confirm_password, user_code]):
            flash("Please fill in all fields.", "error")
            return render_template('register.html', courses=courses, role=role)

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template('register.html', courses=courses, role=role)

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template('register.html', courses=courses, role=role)

        hashed_pw = generate_password_hash(password)

        try:
            if role == 'teacher':
                teacher_courses = request.form.getlist('teacher_courses')
                # For backward compatibility, set the first course as c_id in teacher table
                primary_c_id = teacher_courses[0] if teacher_courses else None
                cur.execute(
                    "INSERT INTO teacher (tno, name, email, password, c_id) VALUES (%s, %s, %s, %s, %s)",
                    (user_code, name, email, hashed_pw, primary_c_id)
                )
                if teacher_courses:
                    for cid in teacher_courses:
                        if cid:
                            cur.execute(
                                "INSERT INTO teacher_course (tno, c_id) VALUES (%s, %s)",
                                (user_code, cid)
                            )
            else:
                cur.execute(
                    "INSERT INTO student (rrn, name, email, password) VALUES (%s, %s, %s, %s)",
                    (user_code, name, email, hashed_pw)
                )
                student_courses = request.form.getlist('student_courses')
                if student_courses:
                    for cid in student_courses:
                        if cid:
                            cur.execute(
                                "INSERT INTO student_enrollment (rrn, c_id) VALUES (%s, %s)",
                                (user_code, cid)
                            )
            conn.commit()
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for('login', role=role))

        except psycopg2.IntegrityError as e:
            conn.rollback()
            if 'email' in str(e):
                flash("This email is already registered.", "error")
            elif 'rrn' in str(e) or 'tno' in str(e):
                flash("This ID number is already registered.", "error")
            else:
                flash("Registration failed. Please try again.", "error")
        except Exception as e:
            conn.rollback()
            flash(f"Registration error: {e}", "error")
        finally:
            conn.close()

        return render_template('register.html', courses=courses, role=role)

    role = request.args.get('role', 'student')
    conn.close()
    return render_template('register.html', courses=courses, role=role)


@app.route('/logout')
def logout():
    """Clear session and redirect to login."""
    session.clear()
    return redirect(url_for('index'))


# ──────────────────────────── Student Dashboard ────────────────────────────

@app.route('/student/dashboard')
@login_required('student')
def student_dashboard():
    """Student's main dashboard — view enrolled courses."""
    rrn = session['user_code']
    conn = get_db()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    try:
        # Get unique courses the student has results/answers in
        cur.execute("""
            SELECT DISTINCT c.c_id, c.course_name
            FROM course c
            WHERE c.c_id IN (
                SELECT c_id FROM results WHERE rrn = %s
                UNION
                SELECT c_id FROM answers WHERE rrn = %s
                UNION
                SELECT c_id FROM student_enrollment WHERE rrn = %s
            )
            ORDER BY c.course_name
        """, (rrn, rrn, rrn))
        courses = cur.fetchall()

    except Exception as e:
        courses = []
        flash(f"Error loading dashboard: {e}", "error")
    finally:
        conn.close()

    return render_template('student_dashboard.html', courses=courses)


@app.route('/student/course/<c_id>')
@login_required('student')
def student_course_details(c_id):
    """View exams and teacher info for a specific course."""
    rrn = session['user_code']
    conn = get_db()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    try:
        # Get course info and teacher
        cur.execute("""
            SELECT c.course_name, t.name as teacher_name
            FROM course c
            LEFT JOIN teacher t ON c.c_id = t.c_id
            WHERE c.c_id = %s
        """, (c_id,))
        course_info = cur.fetchone()

        if not course_info:
            flash("Course not found.", "error")
            return redirect(url_for('student_dashboard'))

        # Get results/exams for this course
        cur.execute("""
            SELECT r.*, e.exam_type
            FROM results r
            JOIN exam e ON r.exam_id = e.exam_id
            WHERE r.rrn = %s AND r.c_id = %s
            ORDER BY r.id DESC
        """, (rrn, c_id))
        results = cur.fetchall()

    except Exception as e:
        flash(f"Error loading course details: {e}", "error")
        return redirect(url_for('student_dashboard'))
    finally:
        conn.close()

    return render_template('student_course_details.html', course=course_info, results=results, c_id=c_id)


@app.route('/student/result/<c_id>/<int:exam_id>')
@login_required('student')
def student_view_result(c_id, exam_id):
    """View detailed breakdown for a specific exam result."""
    rrn = session['user_code']
    conn = get_db()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    try:
        # Get overall result
        cur.execute("""
            SELECT r.*, c.course_name, e.exam_type
            FROM results r
            JOIN course c ON r.c_id = c.c_id
            JOIN exam e ON r.exam_id = e.exam_id
            WHERE r.rrn = %s AND r.c_id = %s AND r.exam_id = %s
        """, (rrn, c_id, exam_id))
        result_summary = cur.fetchone()

        if not result_summary:
            flash("Result not found.", "error")
            return redirect(url_for('student_dashboard'))

        # Get detailed answer breakdown
        cur.execute("""
            SELECT a.q_no, a.answer, a.marks_obtained, a.feedback,
                   q.question, q.max_marks, q.q_type
            FROM answers a
            JOIN questions q ON a.q_no = q.q_no AND a.c_id = q.c_id AND a.exam_id = q.exam_id
            WHERE a.rrn = %s AND a.c_id = %s AND a.exam_id = %s
            ORDER BY a.q_no
        """, (rrn, c_id, exam_id))
        answers = cur.fetchall()

    except Exception as e:
        flash(f"Error loading result: {e}", "error")
        return redirect(url_for('student_dashboard'))
    finally:
        conn.close()

    return render_template('student_view_result.html', summary=result_summary, answers=answers)


# ──────────────────────────── Teacher Dashboard ────────────────────────────

@app.route('/teacher/dashboard')
@login_required('teacher')
def teacher_dashboard():
    """Teacher's main dashboard — view all students, results, manage exams."""
    conn = get_db()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    try:
        # Get teacher courses
        cur.execute("""
            SELECT c.c_id, c.course_name
            FROM teacher t
            JOIN teacher_course tc ON t.tno = tc.tno
            JOIN course c ON c.c_id = tc.c_id
            WHERE t.id = %s
        """, (session['user_id'],))
        teacher_courses = cur.fetchall()
        
        # If no courses in teacher_course, fallback to teacher.c_id
        if not teacher_courses:
            cur.execute("""
                SELECT c.c_id, c.course_name
                FROM teacher t 
                LEFT JOIN course c ON t.c_id = c.c_id 
                WHERE t.id = %s AND t.c_id IS NOT NULL
            """, (session['user_id'],))
            teacher_courses = cur.fetchall()

        if teacher_courses:
            teacher_course_name = ", ".join([f"{c['course_name']} ({c['c_id']})" for c in teacher_courses])
            teacher_course_row = teacher_courses[0] # primary used for uploads
        else:
            teacher_course_name = "No Courses Assigned"
            teacher_course_row = None

        # Get all results
        cur.execute("""
            SELECT r.*, s.name as student_name, c.course_name, e.exam_type
            FROM results r
            JOIN student s ON r.rrn = s.rrn
            JOIN course c ON r.c_id = c.c_id
            JOIN exam e ON r.exam_id = e.exam_id
            ORDER BY r.percentage DESC
        """)
        all_results = cur.fetchall()

        # Get all students
        cur.execute("SELECT id, rrn, name, email FROM student ORDER BY name")
        students = cur.fetchall()

        # Get course specific exams
        cur.execute("""
            SELECT exam_id, exam_type, total_marks, file_path
            FROM exam
            WHERE c_id = %s
        """, (teacher_course_row['c_id'] if teacher_course_row else None,))
        teacher_exams = cur.fetchall()
        
        # We also create a structured list for the UI
        predefined_exams = [
            {'type': 'CAT-1', 'marks': 50},
            {'type': 'CAT-2', 'marks': 50},
            {'type': 'END-SEM', 'marks': 100}
        ]
        
        exam_status = []
        for pe in predefined_exams:
            # find if it exists in teacher_exams
            matched = next((e for e in teacher_exams if e['exam_type'] == pe['type']), None)
            exam_status.append({
                'exam_type': pe['type'],
                'total_marks': pe['marks'],
                'exam_id': matched['exam_id'] if matched else None,
                'file_path': matched['file_path'] if matched else None,
                'is_uploaded': matched is not None and matched['file_path'] is not None
            })

        # Stats
        cur.execute("SELECT COUNT(*) as count FROM student")
        student_count = cur.fetchone()['count']

        cur.execute("SELECT COUNT(*) as count FROM results")
        result_count = cur.fetchone()['count']

        cur.execute("SELECT AVG(percentage) as avg_pct FROM results")
        avg_row = cur.fetchone()
        avg_percentage = round(float(avg_row['avg_pct']), 1) if avg_row['avg_pct'] else 0

        # NEW: Get booklet upload status for all students
        # We check if they have any entries in the 'answers' table
        cur.execute("SELECT rrn, exam_id FROM answers GROUP BY rrn, exam_id")
        uploaded_booklets = {}
        for row in cur.fetchall():
            r = row['rrn']
            e_id = row['exam_id']
            if r not in uploaded_booklets:
                uploaded_booklets[r] = []
            uploaded_booklets[r].append(e_id)

        # NEW: Get evaluation results status for all students
        # Map (rrn, exam_id) -> result object
        evaluated_results = {}
        for r in all_results:
            evaluated_results[(r['rrn'], r['exam_id'])] = r

    except Exception as e:
        teacher_course_name = "Unknown"
        all_results = []
        students = []
        exams = []
        uploaded_booklets = {}
        student_count = 0
        result_count = 0
        avg_percentage = 0
        flash(f"Error loading data: {e}", "error")
    finally:
        conn.close()

    return render_template('teacher_dashboard.html',
                           all_results=all_results,
                           students=students,
                           exams=exam_status,
                           uploaded_booklets=uploaded_booklets,
                           evaluated_results=evaluated_results,
                           student_count=student_count,
                           result_count=result_count,
                           avg_percentage=avg_percentage,
                           teacher_course_name=teacher_course_name,
                           teacher_course_id=teacher_course_row['c_id'] if teacher_course_row else None)


@app.route('/teacher/student/<rrn>')
@login_required('teacher')
def teacher_view_student(rrn):
    """Teacher views detailed results for a specific student."""
    conn = get_db()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    try:
        # Student info
        cur.execute("SELECT rrn, name, email FROM student WHERE rrn = %s", (rrn,))
        student = cur.fetchone()
        if not student:
            flash("Student not found.", "error")
            return redirect(url_for('teacher_dashboard'))

        # Results
        cur.execute("""
            SELECT r.*, c.course_name, e.exam_type
            FROM results r
            JOIN course c ON r.c_id = c.c_id
            JOIN exam e ON r.exam_id = e.exam_id
            WHERE r.rrn = %s
        """, (rrn,))
        results = cur.fetchall()

        # Detailed answers
        cur.execute("""
            SELECT a.q_no, a.answer, a.marks_obtained, a.raw_marks, a.feedback,
                   q.question, q.max_marks, q.q_type
            FROM answers a
            JOIN questions q ON a.q_no = q.q_no AND a.c_id = q.c_id AND a.exam_id = q.exam_id
            WHERE a.rrn = %s
            ORDER BY a.q_no
        """, (rrn,))
        answers = cur.fetchall()

    except Exception as e:
        student = {'rrn': rrn, 'name': 'Unknown', 'email': ''}
        results = []
        answers = []
        flash(f"Error: {e}", "error")
    finally:
        conn.close()

    return render_template('teacher_view_student.html',
                           student=student, results=results, answers=answers)

@app.route('/teacher/upload_qp', methods=['POST'])
@login_required('teacher')
def teacher_upload_qp():
    if 'qp_file' not in request.files:
        flash('No file part', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    file = request.files['qp_file']
    exam_type = request.form.get('exam_type')
    total_marks = request.form.get('total_marks')
    c_id = request.form.get('c_id')
    
    if file.filename == '' or not exam_type or not total_marks or not c_id:
        flash('Missing information or no selected file', 'error')
        return redirect(url_for('teacher_dashboard'))
        
    if file and file.filename.endswith('.pdf'):
        filename = secure_filename(file.filename)
        upload_dir = os.path.join(app.root_path, 'static', 'uploads')
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)
            
        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)
        
        # Call parse_qp logic
        from parse_qp import parse_and_store
        from anskey_gen import generate_anskey_for_exam
        
        db_file_path = f"uploads/{filename}"
        
        exam_id = parse_and_store(
            pdf_path=file_path, 
            target_c_id=c_id, 
            target_exam_type=exam_type, 
            target_total_marks=total_marks
        )
        
        if exam_id:
            # Trigger Answer Key Generation immediately
            generate_anskey_for_exam(exam_id=exam_id, paper_path=file_path)
            
            flash(f'Successfully uploaded, parsed, and generated answer key for {exam_type}!', 'success')
            
            # Update path
            conn = get_db()
            cur = conn.cursor()
            try:
                cur.execute("UPDATE exam SET file_path = %s WHERE exam_id = %s", (db_file_path, exam_id))
                conn.commit()
            except Exception as e:
                app.logger.error(f"Error updating file path: {e}")
            finally:
                conn.close()
        else:
            flash(f'Failed to parse {exam_type} question paper.', 'error')
            
    else:
        flash('Allowed file type is pdf', 'error')
        
    return redirect(url_for('teacher_dashboard'))

@app.route('/teacher/delete_qp', methods=['POST'])
@login_required('teacher')
def teacher_delete_qp():
    exam_id = request.form.get('exam_id')
    file_path = request.form.get('file_path')
    
    if not exam_id:
        flash('Invalid request', 'error')
        return redirect(url_for('teacher_dashboard'))
        
    conn = get_db()
    cur = conn.cursor()
    try:
        # Delete the file
        if file_path:
            full_path = os.path.join(app.root_path, 'static', file_path)
            if os.path.exists(full_path):
                os.remove(full_path)
        
        # Delete the exam completely, which will cascade to questions and others
        cur.execute("DELETE FROM exam WHERE exam_id = %s", (exam_id,))
        conn.commit()
        flash('Question paper deleted successfully.', 'success')
    except Exception as e:
        app.logger.error(f"Error deleting question paper: {e}")
        flash('Failed to delete question paper.', 'error')
    finally:
        conn.close()
    
    return redirect(url_for('teacher_dashboard'))

# ──────────────────────────── Teacher Routes ────────────────────────────

@app.route('/teacher/upload_student_booklet', methods=['POST'])
@login_required('teacher')
def teacher_upload_student_booklet():
    if 'booklet_file' not in request.files:
        flash('No file part', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    file = request.files['booklet_file']
    rrn = request.form.get('rrn')
    exam_id = request.form.get('exam_id')
    
    if file.filename == '' or not rrn or not exam_id:
        flash('Missing student ID, exam, or file.', 'error')
        return redirect(url_for('teacher_dashboard'))

    if file and file.filename.endswith('.pdf'):
        filename = secure_filename(f"booklet_{rrn}_{exam_id}.pdf")
        upload_dir = os.path.join(app.root_path, 'static', 'uploads', 'booklets')
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)
        
        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)

        try:
            # 1. Digitize (Gemini)
            from digitize_answers import digitize_to_json
            json_str = digitize_to_json(file_path)
            
            if not json_str:
                flash("Failed to digitize booklet. Check API key/PDF format.", "error")
                return redirect(url_for('teacher_dashboard'))

            # 2. Save JSON
            json_path = file_path.replace('.pdf', '.json')
            with open(json_path, 'w', encoding='utf-8') as f:
                f.write(json_str)

            # 3. Store in DB
            from store_answers import automate_storage
            conn = get_db()
            cur = conn.cursor()
            cur.execute("SELECT c_id FROM exam WHERE exam_id = %s", (exam_id,))
            c_id = cur.fetchone()[0]
            conn.close()

            success = automate_storage(digitized_json_path=json_path, target_rrn=rrn, target_exam_id=int(exam_id), target_c_id=c_id)
            
            if success:
                flash(f"Successfully uploaded and digitised booklet for {rrn}!", "success")
            else:
                flash("Uploaded but matching to questions failed.", "warning")
        except Exception as e:
            flash(f"Error: {e}", "error")
    else:
        flash('Only PDF files allowed.', 'error')

    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/delete_student_booklet', methods=['POST'])
@login_required('teacher')
def teacher_delete_student_booklet():
    rrn = request.form.get('rrn')
    exam_id = request.form.get('exam_id')

    if not rrn or not exam_id:
        flash('Invalid request', 'error')
        return redirect(url_for('teacher_dashboard'))

    conn = get_db()
    cur = conn.cursor()
    try:
        # Delete answers for this specific student and exam
        cur.execute("DELETE FROM answers WHERE rrn = %s AND exam_id = %s", (rrn, exam_id))
        # Also delete results if any
        cur.execute("DELETE FROM results WHERE rrn = %s AND exam_id = %s", (rrn, exam_id))
        conn.commit()
        flash(f'Answer booklet for student {rrn} deleted successfully.', 'success')
    except Exception as e:
        flash('Failed to delete booklet entries.', 'error')
    finally:
        conn.close()

    return redirect(url_for('teacher_dashboard'))


@app.route('/teacher/evaluate_student', methods=['POST'])
@login_required('teacher')
def teacher_evaluate_student():
    rrn = request.form.get('rrn')
    exam_id = request.form.get('exam_id')

    if not rrn or not exam_id:
        flash('Missing student ID or exam.', 'error')
        return redirect(url_for('teacher_dashboard'))

    try:
        from evaluator import evaluate_answers
        import sys
        # Safely set sys.argv to simulate CLI call within the thread/function
        sys.argv = ['evaluator.py', rrn]
        evaluate_answers()
        flash(f"Evaluation completed for student {rrn}!", "success")
    except Exception as e:
        flash(f"Evaluation Error: {e}", "error")

    return redirect(url_for('teacher_dashboard'))


# ──────────────────────────── Run ────────────────────────────

if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
