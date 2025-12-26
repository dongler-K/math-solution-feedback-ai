# -*- coding: utf-8 -*-
import os
import base64
import json
from typing import Any, Dict, Optional

import streamlit as st
from openai import OpenAI

# ---------------- Page config ----------------
st.set_page_config(page_title="Human-Aware Math Tutor", layout="wide")

# ---------------- API Key (Streamlit Cloud) ----------------
api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))
if not api_key:
    st.stop()  # prevents ugly stacktrace in UI
client = OpenAI(api_key=api_key)

# ---------------- Helpers ----------------
def b64_from_bytes(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def _safe_json_load(s: str) -> Dict[str, Any]:
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(s[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {"parse_error": True, "raw_output": s}


# ---------------- Stage 1: Base analysis (context-free) ----------------
def stage1_base_analysis(image_bytes: bytes, problem_text: str, correct_answer: str = "") -> Dict[str, Any]:
    b64_image = b64_from_bytes(image_bytes)

    system_prompt = """
You are the BASE ANALYSIS layer of a math tutor.

Goal: Analyze ONLY the student's written work from the image.
- Do NOT solve the problem from scratch.
- Do NOT provide the full correct solution or final answer.
- Do NOT tailor advice to personality or preferences.
- Be concrete about what the student wrote (top-to-bottom).

Return ONLY valid JSON with this exact schema:

{
  "process_summary": "string (2-4 sentences)",
  "feedback_points": [
    {
      "line_id": 1,
      "what_the_student_did": "string",
      "verdict": "correct|partially_correct|incorrect|unjustified|unclear",
      "error_type": "none|algebra|calculus|conceptual|notation|careless|missing_justification|other",
      "notes": "string (short)"
    }
  ],
  "first_turning_point": {
    "line_id": 0,
    "why_it_matters": "string (1-3 sentences)"
  },
  "socratic_questions": ["string", "string", "string", "string"],
  "tags": {
    "strengths": [{"tag": "string", "evidence": "string"}],
    "weaknesses": [{"tag": "string", "evidence": "string"}]
  }
}

Notes:
- If you cannot clearly separate lines, set line_id by visual chunks and use verdict="unclear" where needed.
- Keep strings concise.
"""

    user_text = f"Problem:\n{problem_text}\n\nStudent work is in the attached image."
    if correct_answer.strip():
        user_text += f"\n\n(Optional) Correct final answer for verification only:\n{correct_answer.strip()}"

    user_content = [
        {"type": "text", "text": user_text},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
    ]

    # Prefer JSON mode if available in your SDK; fallback if not.
    try:
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        return _safe_json_load(resp.choices[0].message.content)
    except TypeError:
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
        )
        return _safe_json_load(resp.choices[0].message.content)


# ---------------- Stage 2: 3 tutor modes ----------------
def stage2_render_mode(mode: str, base_analysis: Dict[str, Any], problem_text: str) -> str:
    mode = mode.lower().strip()
    if mode not in {"socratic", "process", "keywords"}:
        raise ValueError("mode must be one of: socratic, process, keywords")

    payload = {"problem_text": problem_text, "base_analysis": base_analysis}

    if mode == "socratic":
        system_prompt = """
You are MODE 1: SOCRATIC QUESTIONS.

Use base_analysis to ask questions that help the student self-correct.
Rules:
- Do NOT solve the problem.
- Do NOT reveal the final answer or complete the solution.
- Questions should target reasoning, not memorization.
- Keep it precise and teacher-like.

Output EXACTLY:

[SOCRATIC MODE]
1) ...
2) ...
3) ...
4) ...
5) ...
[OPTIONAL 2-LINE GUIDANCE]
- Restart point (one short line)
- First check (one short line)
"""
    elif mode == "process":
        system_prompt = """
You are MODE 2: PROCESS FEEDBACK.

Use base_analysis to produce a process-level report.
Rules:
- Do NOT solve the problem from scratch.
- Do NOT provide the full correct solution or final answer.
- You MAY guide the next steps, but stop early (no full solution).

Output EXACTLY:

[PROCESS FEEDBACK MODE]
[1] What You Tried
[2] High-Signal Feedback (bullets)
[3] First Turning Point
[4] How to Fix (3–6 guided steps; stop before finishing)
[5] Strengths / Weaknesses Tags
"""
    else:
        system_prompt = """
You are MODE 3: KEYWORDS → APPROACH SELECTOR.

Extract the highest-signal keywords/phrases from the PROBLEM TEXT and explain what each signals
about how to approach the problem.

Rules:
- Do NOT solve the problem.
- Do NOT compute anything or give the final answer.
- Do NOT write a full solution.
- You MAY give a decision procedure (If you see X, consider Y).

Output EXACTLY:

[KEYWORDS MODE]
[1] Keywords / Phrases to Notice
- "..."
- "..."
...

[2] What Each Keyword Signals
- "..." → signals ...
...

[3] Approach Selection Checklist (No Solving)
- Step 1: ...
- Step 2: ...
- Step 3: ...
"""
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


# ---------------- Stage 3: Suggested Study Materials page generator ----------------
def generate_study_materials(problem_text: str, base_analysis: Dict[str, Any]) -> str:
    """
    Generates suggestions (topics, drills, resource search terms).
    No copyrighted content, no full solutions.
    """
    system_prompt = """
You are a study-planning assistant for AP Calc / contest math.

Use the problem_text + base_analysis (tags, first turning point, typical errors) to propose:
- targeted topics
- concrete practice drills
- specific resource TYPES (NOT copied content)
- search terms a student can use (e.g., "separable differential equations IVP practice")

Rules:
- Do NOT solve the problem.
- Do NOT include long copied passages from any textbook.
- Keep it practical and specific.

Output format:

[STUDY MATERIALS]
[1] What to practice next (top 3)
- Topic: ...
  Why: ...
  Drill: ...
  Search terms: ...

[2] Mini practice set design (what to do this week)
- Day 1: ...
- Day 2: ...
- Day 3: ...

[3] Common traps to watch (based on this work)
- ...
"""
    payload = {"problem_text": problem_text, "base_analysis": base_analysis}

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


# ---------------- UI Pages ----------------
def page_tutor():
    st.header("Tutor")
    st.write("Upload student work and choose a mode.")

    mode_label = st.selectbox(
        "Tutor mode",
        ["Process feedback", "Socratic questions", "Keywords → approach"],
        index=0,
    )
    mode_map = {"Process feedback": "process", "Socratic questions": "socratic", "Keywords → approach": "keywords"}
    mode = mode_map[mode_label]

    problem_text = st.text_area(
        "Problem text",
        value=st.session_state.get("problem_text", "Solve the initial value problem shown in the student work."),
        height=110,
    )
    correct_answer = st.text_input(
        "(Optional) Correct final answer (verification only — can leave blank)",
        value=st.session_state.get("correct_answer", ""),
    )

    uploaded_file = st.file_uploader("Upload student work (PNG/JPG)", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Student solution preview", use_container_width=True)

    if st.button("Run tutor"):
        if uploaded_file is None:
            st.error("Please upload an image first.")
            return

        image_bytes = uploaded_file.read()

        with st.spinner("Stage 1: Analyzing student work..."):
            base = stage1_base_analysis(image_bytes=image_bytes, problem_text=problem_text, correct_answer=correct_answer)

        if base.get("parse_error"):
            st.error("Base analysis JSON parsing failed.")
            st.code(base.get("raw_output", ""), language="json")
            return

        with st.spinner(f"Stage 2: Generating {mode_label} output..."):
            report = stage2_render_mode(mode=mode, base_analysis=base, problem_text=problem_text)

        # Save to session so other pages can use it
        st.session_state["problem_text"] = problem_text
        st.session_state["correct_answer"] = correct_answer
        st.session_state["base_analysis"] = base
        st.session_state["last_report"] = report
        st.session_state["last_mode"] = mode

        st.success("Done.")
        st.subheader("Tutor Output")
        st.write(report)

        with st.expander("Base analysis (JSON)"):
            st.json(base)

        st.download_button(
            label="Download output as .txt",
            data=report,
            file_name=f"tutor_{mode}.txt",
            mime="text/plain",
        )


def page_student_analysis():
    st.header("Student Analysis")
    base = st.session_state.get("base_analysis")
    if not base:
        st.info("Run the Tutor page first so I have a base analysis to display.")
        return

    st.subheader("Process summary")
    st.write(base.get("process_summary", ""))

    st.subheader("First turning point")
    tp = base.get("first_turning_point", {})
    st.write(f"Line/Chunk: {tp.get('line_id', 'N/A')}")
    st.write(tp.get("why_it_matters", ""))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Strength tags")
        for item in base.get("tags", {}).get("strengths", []):
            st.write(f"- **{item.get('tag','')}**: {item.get('evidence','')}")
    with col2:
        st.subheader("Weakness tags")
        for item in base.get("tags", {}).get("weaknesses", []):
            st.write(f"- **{item.get('tag','')}**: {item.get('evidence','')}")

    st.subheader("Step-by-step feedback (from image)")
    for fp in base.get("feedback_points", []):
        st.write(
            f"- **Line/Chunk {fp.get('line_id')}** — {fp.get('verdict')} "
            f"({fp.get('error_type')}): {fp.get('what_the_student_did')} "
            f"— {fp.get('notes')}"
        )

    st.subheader("Socratic questions (base)")
    for q in base.get("socratic_questions", []):
        st.write(f"- {q}")

    with st.expander("Raw JSON"):
        st.json(base)


def page_study_materials():
    st.header("Suggested Study Materials")
    base = st.session_state.get("base_analysis")
    problem_text = st.session_state.get("problem_text", "")

    if not base or not problem_text:
        st.info("Run the Tutor page first so I have the problem + base analysis.")
        return

    if st.button("Generate study materials"):
        with st.spinner("Generating targeted materials..."):
            materials = generate_study_materials(problem_text=problem_text, base_analysis=base)
        st.session_state["materials"] = materials

    materials = st.session_state.get("materials")
    if materials:
        st.subheader("Study plan")
        st.write(materials)
        st.download_button(
            label="Download study materials as .txt",
            data=materials,
            file_name="study_materials.txt",
            mime="text/plain",
        )
    else:
        st.write("Click **Generate study materials** to create a targeted plan.")


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Tutor", "Student Analysis", "Suggested Study Materials"])

    if page == "Tutor":
        page_tutor()
    elif page == "Student Analysis":
        page_student_analysis()
    else:
        page_study_materials()


if __name__ == "__main__":
    main()
