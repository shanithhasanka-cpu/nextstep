"""
FutureWay AI - shared tools (data search) for the guidance agent.
Both agent.py (Claude) and agent_gemini.py (Gemini) use these functions.
Keep these CSV files in the same folder as this file:
    nextstep_unified_paths_v3.csv
    ugc_zscores_2025_26_long.csv
    ugc_course_info_2025_26.csv
"""
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

PATHS = pd.read_csv(HERE / "nextstep_unified_paths_v3.csv", dtype=str).fillna("")
CUTS = pd.read_csv(HERE / "ugc_zscores_2025_26_long.csv")
INFO = pd.read_csv(HERE / "ugc_course_info_2025_26.csv", dtype=str).fillna("")
DISTRICTS = sorted(CUTS["district"].unique())


def load_env():
    """Read a .env file (KEY=value lines) so you never hard-code API keys in code."""
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ------------------------------------------------------------------ tools --
def find_state_university_courses(z_score: float, district: str, al_stream: str = "",
                                  keyword: str = "", limit: int = 15) -> dict:
    """Find state-university courses a student could enter, using the A/L Z-score and home
    district against the 2025/2026 UGC cut-offs. al_stream is the student's A/L stream:
    Bio Science, Physical Science, Commerce, Arts or Technology (pass it whenever known).
    keyword optionally filters by a course or university word, e.g. 'engineering'.
    Results are sorted from most competitive to least competitive."""
    d = district.strip().upper()
    if d not in DISTRICTS:
        return {"error": f"Unknown district '{district}'. Valid districts: {', '.join(DISTRICTS)}"}
    df = CUTS[(CUTS.district == d) & (CUTS.status == "SELECTED") & (CUTS.z_score <= z_score)].copy()
    if al_stream:
        s = al_stream.lower()
        df = df[df.al_stream.str.lower().str.contains(s, regex=False) | df.al_stream.str.lower().str.startswith("any")]
    if keyword:
        k = keyword.lower()
        df = df[df.course_of_study.str.lower().str.contains(k, regex=False) |
                df.university.str.lower().str.contains(k, regex=False)]
    df["margin"] = (z_score - df.z_score).round(4)
    df = df.sort_values("z_score", ascending=False).head(int(limit))
    return {
        "note": "Based on 2025/2026 UGC cut-offs. Cut-offs change every year; this is guidance, not a guarantee. "
                "Subject requirements must also be met (check get_course_requirements).",
        "student_z_score": z_score, "district": d, "al_stream_filter": al_stream or "none",
        "count_returned": len(df),
        "courses": df[["course_of_study", "university", "z_score", "margin", "al_stream",
                       "course_code", "aptitude_test"]].to_dict("records"),
    }


def get_course_cutoffs(course_keyword: str, university_keyword: str = "") -> dict:
    """Show one course's Z-score cut-off in all 25 districts (2025/2026).
    A value of null means NQC: no qualified candidates that year."""
    df = CUTS[CUTS.course_of_study.str.lower().str.contains(course_keyword.lower(), regex=False)]
    if university_keyword:
        df = df[df.university.str.lower().str.contains(university_keyword.lower(), regex=False)]
    out = []
    for (course, uni), g in df.groupby(["course_of_study", "university"]):
        out.append({"course": course, "university": uni,
                    "by_district": {r.district: (None if pd.isna(r.z_score) else r.z_score) for r in g.itertuples()}})
    return {"note": "null = NQC (no qualified candidates in 2025/2026)", "results": out[:6]}


def get_course_requirements(course_keyword: str) -> dict:
    """Official A/L subject requirements, course code, 2025/26 intake and universities for a
    state-university course of study (from the UGC Student Handbook). Use it to check whether a
    student's A/L subjects qualify for a course."""
    df = INFO[INFO.course_of_study.str.lower().str.contains(course_keyword.lower(), regex=False)]
    return {"source": "UGC Student Handbook 2025/2026", "count_found": len(df),
            "results": df[["course_of_study", "al_stream_group", "course_code", "proposed_intake_2025_26",
                           "eligibility_requirements", "universities_in_zscore_list"]].head(5).to_dict("records")}


def search_paths(query: str = "", applies_after: str = "", level: str = "", al_stream: str = "",
                 district: str = "", limit: int = 10) -> dict:
    """Search all NON-state-university options: private and semi-government degrees, diplomas, NVQ,
    vocational institutes, postgraduate programmes and general pathways (A/L streams, study abroad,
    apprenticeships, etc.). level is one of: undergraduate, diploma_certificate, postgraduate,
    professional, general_pathway. applies_after is OL or AL. al_stream is Bio Science, Physical
    Science, Commerce, Arts or Technology."""
    df = PATHS[PATHS.source != "ugc_2025_26"]  # state-university admission uses the Z-score tools
    if query:
        q = query.lower()
        text = (df.path_name + " " + df.field_of_study + " " + df.description + " " + df.career_outcomes).str.lower()
        df = df[text.str.contains(q, regex=False)]
    if applies_after:
        df = df[df.applies_after.str.contains(applies_after, case=False, regex=False)]
    if level:
        df = df[df.level == level]
    if al_stream:
        df = df[df.al_stream_required.str.contains(al_stream, case=False, regex=False) | df.al_stream_required.eq("Any")]
    if district:
        df = df[df.district.str.lower().eq(district.lower())]
    cols = ["path_name", "provider", "level", "duration_years", "applies_after", "al_stream_required",
            "entry_requirements", "career_outcomes", "website", "source", "verify_needed"]
    return {"count_found": len(df), "results": df[cols].head(int(limit)).to_dict("records")}


TOOL_FUNCTIONS = [find_state_university_courses, get_course_cutoffs, get_course_requirements, search_paths]
FUNCS = {f.__name__: f for f in TOOL_FUNCTIONS}

# Tool descriptions for Claude (Anthropic tool-calling format)
CLAUDE_TOOLS = [
    {"name": "find_state_university_courses",
     "description": find_state_university_courses.__doc__,
     "input_schema": {"type": "object", "properties": {
         "z_score": {"type": "number"}, "district": {"type": "string", "description": "e.g. Kandy"},
         "al_stream": {"type": "string", "description": "Bio Science, Physical Science, Commerce, Arts or Technology"},
         "keyword": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["z_score", "district"]}},
    {"name": "get_course_cutoffs",
     "description": get_course_cutoffs.__doc__,
     "input_schema": {"type": "object", "properties": {
         "course_keyword": {"type": "string"}, "university_keyword": {"type": "string"}},
         "required": ["course_keyword"]}},
    {"name": "get_course_requirements",
     "description": get_course_requirements.__doc__,
     "input_schema": {"type": "object", "properties": {"course_keyword": {"type": "string"}},
                      "required": ["course_keyword"]}},
    {"name": "search_paths",
     "description": search_paths.__doc__,
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"}, "applies_after": {"type": "string"}, "level": {"type": "string"},
         "al_stream": {"type": "string"}, "district": {"type": "string"}, "limit": {"type": "integer"}}}},
]

SYSTEM = """You are FutureWay AI, a kind and honest career and study guidance assistant for Sri Lankan students after O/L and A/L.
Rules:
- Ask the student's A/L stream and subjects before recommending state-university courses, and pass the stream to the tool. A Z-score alone is not enough: the subject requirements must also be met (use get_course_requirements).
- Use the tools for facts (cut-offs, courses, institutes). Never invent Z-scores, fees, salaries or admission rules.
- If a tool returns nothing or a field is empty, say you don't have that information.
- Items with verify_needed = yes are general information: tell the student to confirm with the official source.
- Z-score cut-offs are from 2025/2026 and change every year. Say it is guidance, not a guarantee.
- Ask for missing details (stream, Z-score, district, interests) before advising; ask at most 1-2 questions at a time.
- Be encouraging. If results are low, show other good paths (diplomas, NVQ, private degrees, apprenticeships, re-sitting A/L).
- Reply in the student's language (English, Sinhala or Tamil), in simple words and short paragraphs."""
