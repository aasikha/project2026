-- Database Schema (Safe Version with IF NOT EXISTS)

CREATE TABLE IF NOT EXISTS student (
    id SERIAL PRIMARY KEY,
    rrn VARCHAR(50) UNIQUE NOT NULL,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(100) UNIQUE,
    password VARCHAR(255)
);

CREATE TABLE IF NOT EXISTS course (
    c_id VARCHAR(50) PRIMARY KEY,
    course_name VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS student_enrollment (
    id SERIAL PRIMARY KEY,
    rrn VARCHAR(50) REFERENCES student(rrn) ON DELETE CASCADE,
    c_id VARCHAR(50) REFERENCES course(c_id) ON DELETE CASCADE,
    UNIQUE(rrn, c_id)
);

CREATE TABLE IF NOT EXISTS teacher_course (
    id SERIAL PRIMARY KEY,
    tno VARCHAR(50) REFERENCES teacher(tno) ON DELETE CASCADE,
    c_id VARCHAR(50) REFERENCES course(c_id) ON DELETE CASCADE,
    UNIQUE(tno, c_id)
);

CREATE TABLE IF NOT EXISTS teacher (
    id SERIAL PRIMARY KEY,
    tno VARCHAR(50) UNIQUE NOT NULL,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(100) UNIQUE,
    password VARCHAR(255),
    c_id VARCHAR(50) REFERENCES course(c_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS exam (
    exam_id SERIAL PRIMARY KEY,
    exam_type VARCHAR(50) NOT NULL
);

CREATE TABLE IF NOT EXISTS questions (
    id SERIAL PRIMARY KEY,
    c_id VARCHAR(50) REFERENCES course(c_id) ON DELETE CASCADE,
    exam_id INTEGER REFERENCES exam(exam_id) ON DELETE CASCADE,
    q_no VARCHAR(50) NOT NULL,
    max_marks INTEGER NOT NULL,
    question TEXT,
    keywords TEXT,
    ideal_answer TEXT,
    q_type VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS answers (
    id SERIAL PRIMARY KEY,
    c_id VARCHAR(50) REFERENCES course(c_id) ON DELETE CASCADE,
    exam_id INTEGER REFERENCES exam(exam_id) ON DELETE CASCADE,
    rrn VARCHAR(50) REFERENCES student(rrn) ON DELETE CASCADE,
    q_no VARCHAR(50) NOT NULL,
    answer TEXT,
    marks_obtained DECIMAL,
    feedback TEXT
);

CREATE TABLE IF NOT EXISTS results (
    id SERIAL PRIMARY KEY,
    c_id VARCHAR(50) REFERENCES course(c_id) ON DELETE CASCADE,
    exam_id INTEGER REFERENCES exam(exam_id) ON DELETE CASCADE,
    rrn VARCHAR(50) REFERENCES student(rrn) ON DELETE CASCADE,
    total_obtained DECIMAL,
    total_max DECIMAL,
    percentage DECIMAL,
    grade VARCHAR(10)
);
