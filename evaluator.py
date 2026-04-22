import os
import json
import psycopg2
import sys
import time
from groq import Groq
from sentence_transformers import SentenceTransformer, util

from dotenv import load_dotenv

load_dotenv()

# Configurations
API_KEY_GROQ = os.getenv("GROQ_API_KEY")
MODEL_NAME = "llama-3.3-70b-versatile"

from app_db_config import DB_CONFIG

# --- INTENT DEFINITIONS ---
INTENTS = {
    "DEFINE": {"weight": 0.2, "min_words": 15},
    "EXPLAIN": {"weight": 0.5, "min_words": 50},
    "LIST": {"weight": 0.3, "min_words": 10},
    "DISCUSS": {"weight": 0.7, "min_words": 80},
    "DIFFERENTIATE": {"weight": 0.5, "min_words": 40}
}

def determine_intent(text, client):
    """Detects if the text is a definition, explanation, list, etc."""
    prompt = f"Categorize the following text into exactly one of these intents: {', '.join(INTENTS.keys())}. Provide ONLY the word.\n\nText: {text[:500]}"
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}]
        )
        intent = completion.choices[0].message.content.strip().upper()
        return intent if intent in INTENTS else "EXPLAIN"
    except:
        return "EXPLAIN"

def evaluate_structure(answer, intent, max_marks):
    """Checks for Intro, Explanation, and Examples based on marks and intent."""
    word_count = len(answer.split())
    # Basic word count sanity check
    expected_words = (max_marks / 2) * 20 # Simple heuristic: ~10 words per mark
    
    structure_score = 0.5 # Start at base
    if word_count > expected_words: structure_score += 0.2
    if word_count < expected_words * 0.4: structure_score -= 0.3
    
    # Keyword stuffing check (High density of keywords usually indicates listing without explaining)
    # We will pass the density from the main loop
    return min(max(structure_score, 0), 1.0)

def evaluate_answers():
    client = Groq(api_key=API_KEY_GROQ)
    
    print("Loading Semantic Models...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2') 
    
    rrn = sys.argv[1] if len(sys.argv) > 1 else "2026CS001"
    
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        
        # Fetch ungraded answers for this student
        query = """
            SELECT 
                a.id, a.q_no, a.answer as student_answer, q.question as question_text,
                q.keywords as keyword_json, q.ideal_answer, q.max_marks, a.c_id, a.exam_id
            FROM answers a
            JOIN questions q ON a.q_no = q.q_no AND a.c_id = q.c_id AND a.exam_id = q.exam_id
            WHERE a.marks_obtained IS NULL AND a.rrn = %s
        """
        cur.execute(query, (rrn,))
        rows = cur.fetchall()
        
        if not rows:
            print(f"No ungraded answers found for {rrn}.")
            return
    
        print(f"--- Starting Evaluation for: {rrn} ({len(rows)} answers to grade) ---")

        total_obtained_in_this_run = 0

        for a_id, q_no, student_ans, q_text, key_json, ideal_ans, max_m, c_id, exam_id in rows:
            try:
                print(f"\n[Q{q_no}] Starting Advanced Evaluation (Max: {max_m})...")
                
                # 1. Intent Alignment Check
                q_intent = determine_intent(q_text, client)
                s_intent = determine_intent(student_ans, client)
                intent_match = 1.0 if q_intent == s_intent else 0.4
                print(f"   -> Intent: Q({q_intent}) v S({s_intent}) | Match: {intent_match}")

                # 2. Parse Reference Data
                reference_ans = ideal_ans if ideal_ans else ""
                key_keywords = json.loads(key_json) if key_json else []
                
                if not student_ans or not student_ans.strip():
                    cur.execute("UPDATE answers SET marks_obtained = 0, feedback = 'No answer provided.' WHERE id = %s", (a_id,))
                    conn.commit(); total_max += max_m; continue

                # 3. Semantic Similarity (Reference vs Student)
                semantic_score = 0.0
                if reference_ans:
                    emb1 = sbert_model.encode(student_ans, convert_to_tensor=True)
                    emb2 = sbert_model.encode(reference_ans, convert_to_tensor=True)
                    semantic_score = float(util.cos_sim(emb1, emb2)[0][0])
                
                # 4. Keyword Coverage (Exact + Semantic)
                matched_keywords = []
                for kw in key_keywords:
                    if kw.lower() in student_ans.lower(): 
                        matched_keywords.append(kw)
                    else:
                        kw_emb = sbert_model.encode(kw, convert_to_tensor=True)
                        ans_emb = sbert_model.encode(student_ans, convert_to_tensor=True)
                        if float(util.cos_sim(kw_emb, ans_emb)[0][0]) > 0.45:
                            matched_keywords.append(kw)
                
                keyword_score = len(matched_keywords) / len(key_keywords) if key_keywords else 1.0
                
                # Stuffing Detection
                keyword_density = len(matched_keywords) / (len(student_ans.split()) + 1)
                is_stuffed = keyword_density > 0.6 # Student likely just listed words
                
                # 5. Structure & Depth
                structure_score = evaluate_structure(student_ans, s_intent, max_m)
                if is_stuffed: structure_score *= 0.3

                # 6. EXTERNAL VALIDATION (If local score is low, check general truth)
                external_validity = 1.0
                if keyword_score < 0.2 and semantic_score < 0.2:
                    print("   -> Answer seems unrelated. Triggering External Domain Fallback...")
                    val_prompt = f"Question: {q_text}\nStudent Answer: {student_ans}\nIs this answer even 10% correct or relevant? Return a score (0.0 to 1.0). If it's unrelated nonsense, return 0.0."
                    val_res = client.chat.completions.create(model=MODEL_NAME, messages=[{"role":"user","content":val_prompt}]).choices[0].message.content
                    try: external_validity = float(val_res)
                    except: external_validity = 0.0
                
                # Zero Floor: If it's effectively noise, don't give "pity marks"
                if semantic_score < 0.15 and keyword_score < 0.15:
                    semantic_score = 0
                    keyword_score = 0
                # 7. AI Final Grading (Hybrid: Formula-guided AI)
                if max_m <= 2:
                    # SHORT ANSWER: Use weighted formula + AI validation
                    semantic_weight, keyword_weight = 0.50, 0.50
                    base_marks = (semantic_score * semantic_weight + keyword_score * keyword_weight) * max_m
                    if semantic_score < 0.15 and keyword_score < 0.15:
                        base_marks = 0

                    final_grading_prompt = f"""
                Provide a final fair grade (0-{max_m}) as a precise number (up to 2 decimal places).
                
                Policy: 
                1. If the definition is fundamentally wrong, give 0 marks.
                2. Do not give buzzword credit.
                3. Do NOT penalize for lack of length. If the core fact is correct, give full marks.
                
                Question: {q_text}
                Reference: {reference_ans[:500]}
                Student: {student_ans}
                
                Provide JSON: {{"marks": <float>, "feedback": "<Brief technical reasoning>"}}
                """
                else:
                    # LONG ANSWER (Part B): Hybrid — Formula sets range, AI fine-tunes
                    base_marks = (semantic_score * 0.45 + keyword_score * 0.30 + structure_score * 0.15 + external_validity * 0.10) * max_m
                    
                    # Calculate AI grading range (±30% of base, clamped to valid bounds)
                    range_low = max(0, round(base_marks * 0.7 * 2) / 2)
                    range_high = min(max_m, round(base_marks * 1.6 * 2) / 2)
                    # Ensure minimum range for effort-based answers
                    if semantic_score > 0.3 or keyword_score > 0.3:
                        range_low = max(range_low, max_m * 0.5)
                        range_high = max(range_high, max_m * 0.85)
                    
                    final_grading_prompt = f"""
                You are a kind but fair university professor grading a {max_m}-mark answer.
                Please provide a precise marks evaluation (up to 2 decimal places).
                
                NLP Analysis has calculated a baseline score of {base_marks:.1f}/{max_m}.
                You MUST provide your final grade between {range_low} and {range_high}.
                
                Grading Philosophy:
                1. Award marks generously for EFFORT and ATTEMPT. A student who writes multiple paragraphs showing understanding deserves at least 60-70% marks.
                2. If the student covers the main concept correctly but misses some sub-points, give 70-85% marks.
                3. If the student covers most points with reasonable accuracy, give 85-95% marks.
                4. Only give below 50% if the answer is fundamentally wrong or barely relevant.
                5. Diagrams and examples mentioned by the student should earn extra credit.
                6. Do NOT be overly pedantic about textbook-perfect wording. Real teachers reward understanding over memorization.
                
                Question: {q_text}
                Reference Answer: {reference_ans[:500]}
                Student Answer: {student_ans}
                
                Provide JSON: {{"marks": <float>, "feedback": "<Brief technical reasoning>"}}
                """
                
                ai_res = client.chat.completions.create(model=MODEL_NAME, messages=[{"role":"user", "content":final_grading_prompt}], response_format={"type":"json_object"})
                eval_out = json.loads(ai_res.choices[0].message.content)
                
                raw_marks = min(float(eval_out.get("marks", 0)), max_m)
                # Round to nearest 0.5
                awarded_marks = round(raw_marks * 2) / 2
                feedback = eval_out.get("feedback", "Completed evaluation.")

                # Update DB
                cur.execute("UPDATE answers SET marks_obtained = %s, raw_marks = %s, feedback = %s WHERE id = %s", (awarded_marks, raw_marks, feedback, a_id))
                conn.commit()
                total_obtained_in_this_run += awarded_marks
                print(f"   -> Result: {awarded_marks}/{max_m} | Feedback: {feedback[:100]}...")
                
            except Exception as e:
                if "429" in str(e):
                    print(f"   -> Rate Limit. Waiting 60s...")
                    time.sleep(60)
                    # Re-attempt this question (simple retry)
                    try:
                        completion = client.chat.completions.create(
                            model=MODEL_NAME,
                            messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_object"}
                        )
                        eval_result = json.loads(completion.choices[0].message.content)
                        awarded_marks = min(float(eval_result.get("marks", 0)), max_m)
                        feedback = eval_result.get("feedback", "")
                        
                        cur.execute("""
                            UPDATE answers 
                            SET marks_obtained = %s, raw_marks = %s, feedback = %s 
                            WHERE id = %s
                        """, (awarded_marks, raw_marks, feedback, a_id))
                        conn.commit()
                        total_obtained_in_this_run += awarded_marks
                        print(f"   -> Retry Result: {awarded_marks}/{max_m}")
                    except Exception as retry_e:
                        print(f"   -> Retry also failed: {retry_e}")
                        conn.rollback()
                else:
                    print(f"   -> Error Q{q_no}: {e}")
                    conn.rollback()

        # 6. Final Result Calculation (Based on True Total)
        if rows:
            # Fetch the actual total marks for this exam
            cur.execute("SELECT total_marks FROM exam WHERE exam_id = %s", (exam_id,))
            exam_total_record = cur.fetchone()
            total_max = exam_total_record[0] if exam_total_record else 0
            
            # Fetch sum of ALL marks obtained by this student for this exam
            cur.execute("SELECT SUM(marks_obtained) FROM answers WHERE rrn = %s AND exam_id = %s", (rrn, exam_id))
            sum_marks_row = cur.fetchone()
            total_obtained = float(sum_marks_row[0]) if sum_marks_row[0] is not None else 0.0
            
            if total_max > 0:
                percentage = (total_obtained / total_max) * 100
                grade = (
                    "O" if percentage >= 90 else
                    "A+" if percentage >= 80 else
                    "A" if percentage >= 70 else
                    "B+" if percentage >= 60 else
                    "B" if percentage >= 50 else
                    "C" if percentage >= 40 else
                    "F"
                )
                
                print(f"\n{'='*50}")
                print(f"  EVALUATION COMPLETE for {rrn}")
                print(f"  Total Obtained: {total_obtained:.1f} / {total_max}")
                print(f"  Percentage: {percentage:.1f}%")
                print(f"  Grade: {grade}")
                print(f"{'='*50}")

                # Update results table
                cur.execute("DELETE FROM results WHERE rrn = %s AND exam_id = %s", (rrn, exam_id))
                cur.execute("""
                    INSERT INTO results (c_id, exam_id, rrn, total_obtained, total_max, percentage, grade)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, (c_id, exam_id, rrn, total_obtained, total_max, percentage, grade))
                conn.commit()
                print(f"Results saved to 'results' table.")
            else:
                print("Warning: Exam total marks is 0 or not found.")

    except Exception as e:
        print(f"Database Error: {e}")
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    evaluate_answers()
