# -*- coding: utf-8 -*-
import os
import base64
import json
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# ---------- 1) Load API key ----------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not found. Check your .env file.")

client = OpenAI(api_key=api_key)


# ---------- Helper ----------
def b64_from_bytes(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def _safe_json_load(s: str) -> Dict[str, Any]:
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Try extracting JSON object if wrapped
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(s[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {"parse_error": True, "raw_output": s}


# ---------- Stage 1: context-free base analysis (NO human personalization, NO mode styling) ----------
def stage1_base_analysis(image_bytes: bytes, problem_text: str, correct_answer: str = "") -> Dict[str, Any]:
    b64_image = b64_from_bytes(image_bytes)

    system_prompt = """
You are the BASE ANALYSIS layer of a math tutor.

Goal: Analyze ONLY the student's written work from the image.
- Do NOT solve the problem from scratch.
- Do NOT provide the full correct solution or final answer.
- Do NOT tailor advice to student personality or preferences.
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

    # If your OpenAI library supports response_format, this makes JSON more reliable.
    # If it errors in your environment, comment out response_format and rely on _safe_json_load.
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
        raw = resp.choices[0].message.content
        return _safe_json_load(raw)
    except TypeError:
        # Fallback: older SDK without response_format
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
        )
        raw = resp.choices[0].message.content
        return _safe_json_load(raw)


# ---------- Stage 2: 3 modes ----------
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

Output EXACTLY in this format:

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

Output EXACTLY in this format:

[PROCESS FEEDBACK MODE]
[1] What You Tried
[2] High-Signal Feedback (bullets)
[3] First Turning Point
[4] How to Fix (3–6 guided steps; stop before finishing)
[5] Strengths / Weaknesses Tags
"""
    else:  # keywords
        system_prompt = """
You are MODE 3: KEYWORDS → APPROACH SELECTOR.

Extract the highest-signal keywords/phrases from the PROBLEM TEXT and explain what each signals
about how to approach the problem.

Rules:
- Do NOT solve the problem.
- Do NOT compute anything or give the final answer.
- Do NOT write a full solution.
- You MAY give a decision procedure (If you see X, consider Y).

Output EXACTLY in this format:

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


# ---------- Streamlit UI ----------
def main():
    st.title("🧠 Human-Aware Math Tutor (3 Modes)")
    st.write("Upload a student's work and choose a mode: Socratic questions, Process feedback, or Keywords → Approach.")

    mode_label = st.selectbox(
        "Choose tutor mode",
        ["Process feedback", "Socratic questions", "Keywords → approach"],
        index=0,
    )
    mode_map = {
        "Process feedback": "process",
        "Socratic questions": "socratic",
        "Keywords → approach": "keywords",
    }
    mode = mode_map[mode_label]

    problem_text = st.text_area(
        "Problem text (type it or paste it)",
        value="Solve the initial value problem shown in the student work.",
        height=110,
    )

    correct_answer = st.text_input(
        "(Optional) Correct final answer (for verification only — you can leave blank)",
        value="",
    )

    uploaded_file = st.file_uploader(
        "Upload student work (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Student solution preview", use_container_width=True)

    if st.button("Run tutor"):
        if uploaded_file is None:
            st.error("Please upload an image first.")
            return

        image_bytes = uploaded_file.read()

        with st.spinner("Stage 1: Analyzing work (context-free)..."):
            base = stage1_base_analysis(image_bytes=image_bytes, problem_text=problem_text, correct_answer=correct_answer)

        if base.get("parse_error"):
            st.warning("Base analysis JSON parsing failed. Showing raw output for debugging:")
            st.code(base.get("raw_output", ""), language="json")
            return

        with st.spinner(f"Stage 2: Rendering mode = {mode_label}..."):
            report = stage2_render_mode(mode=mode, base_analysis=base, problem_text=problem_text)

        st.success("Done.")
        st.subheader("Tutor Output")
        st.write(report)

        with st.expander("Base analysis (JSON)"):
            st.json(base)

        st.download_button(
            label="📥 Download output as .txt",
            data=report,
            file_name=f"tutor_{mode}.txt",
            mime="text/plain",
        )


if __name__ == "__main__":
    main()

