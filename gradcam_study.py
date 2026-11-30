"""Grad-CAM reader study: clinicians pick the activation map that best localizes the finding.

Readers rank all five maps from best to worst. Models are blinded as Model A-E per case using gradcam_reader_study/blinding_key.csv. The browser only
ever sees letters; the letter -> model mapping is resolved server-side and stored with each response.
Responses and session logs are written to their own files, separate from the BRSET review study.
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import re
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from flask import Blueprint, Flask, Response, abort, redirect, render_template_string, request, send_file, session as browser_session, url_for

ROOT = Path(__file__).resolve().parent
GRADCAM_DIR = Path(os.environ.get("GRADCAM_STUDY_DIR", ROOT / "gradcam_reader_study"))
SELECTED_CASES_CSV = GRADCAM_DIR / "selected_cases.csv"
BLINDING_KEY_CSV = GRADCAM_DIR / "blinding_key.csv"
MODEL_LETTERS = ["A", "B", "C", "D", "E"]
IMAGE_KINDS = {"overlay", "heatmap"}
CONFIDENCE_LEVELS = ("low", "medium", "high")
CASE_ORDER_SEED = 20261130
MODEL_NAMES = ["MedNomaly-H", "MedNomaly-HD", "RETFound-MAE", "RETFound-DINOv2", "RetiZero"]

# Full condition names keyed by JSIEC class ID, from Supplementary Table 1 of Cen et al., Nat Commun 2021
# (doi:10.1038/s41467-021-25138-w), with abbreviations expanded per the paper's abbreviation list and Methods.
# Values are (full name, parent category shown for subclasses or None).
CONDITION_NAMES: dict[str, tuple[str, str | None]] = {
    "0.0": ("Normal fundus", None),
    "0.1": ("Tessellated fundus", None),
    "0.2": ("Large optic cup", None),
    "0.3": ("Mild nonproliferative diabetic retinopathy (DR1)", None),
    "1.0": ("Moderate nonproliferative diabetic retinopathy (DR2)", "Referable diabetic retinopathy"),
    "1.1": ("Severe nonproliferative or proliferative diabetic retinopathy (DR3)", "Referable diabetic retinopathy"),
    "2.0": ("Branch retinal vein occlusion (BRVO)", "Retinal vein occlusion (RVO)"),
    "2.1": ("Central retinal vein occlusion (CRVO)", "Retinal vein occlusion (RVO)"),
    "3": ("Retinal artery occlusion (RAO)", None),
    "4": ("Rhegmatogenous retinal detachment (RD)", None),
    "5.0": ("Central serous chorioretinopathy (CSCR)", "Posterior serous/exudative retinal detachment"),
    "5.1": ("Vogt-Koyanagi-Harada (VKH) disease", "Posterior serous/exudative retinal detachment"),
    "6": ("Maculopathy", None),
    "7": ("Epiretinal membrane (ERM)", None),
    "8": ("Macular hole (MH)", None),
    "9": ("Pathological myopia", None),
    "10.0": ("Possible glaucoma", "Optic nerve degeneration"),
    "10.1": ("Optic atrophy", "Optic nerve degeneration"),
    "11": ("Severe hypertensive retinopathy", None),
    "12": ("Disc swelling and elevation", None),
    "13": ("Dragged disc", None),
    "14": ("Congenital disc abnormality", None),
    "15.0": ("Retinitis pigmentosa (RP)", "Pigmentary degeneration"),
    "15.1": ("Bietti crystalline dystrophy", "Pigmentary degeneration"),
    "16": ("Peripheral retinal degeneration and break", None),
    "17": ("Myelinated nerve fiber", None),
    "18": ("Vitreous particles", None),
    "19": ("Fundus neoplasm", None),
    "20": ("Massive hard exudates", None),
    "21": ("Yellow-white spots/flecks", None),
    "22": ("Cotton-wool spots", None),
    "23": ("Vessel tortuosity", None),
    "24": ("Chorioretinal atrophy/coloboma", None),
    "25": ("Preretinal haemorrhage", None),
    "26": ("Fibrosis", None),
    "27": ("Laser spots", None),
    "28": ("Silicon oil in eye", None),
    "29.0": ("Blur fundus without proliferative diabetic retinopathy (PDR)", "Blur fundus"),
    "29.1": ("Blur fundus with suspected proliferative diabetic retinopathy (PDR)", "Blur fundus"),
}

RESPONSE_FIELDS = [
    "timestamp",
    "reader_id",
    "reader_name",
    "designation",
    "years_experience",
    "contact",
    "case_id",
    "case_position",
    "class",
    "ranking_letters",
    "ranking_models",
    *[f"rank_{position}_model" for position in range(1, len(MODEL_LETTERS) + 1)],
    *[f"rank_of_{model}" for model in MODEL_NAMES],
    "confidence",
    "none_relevant",
    "comments",
    "review_time_seconds",
    "total_review_time_seconds",
    "save_count",
    "letter_mapping_json",
]
SESSION_LOG_FIELDS = ["timestamp", "event", "reader_id", "reader_name", "contact", "case_id", "case_position", "ranking_letters", "review_time_seconds", "answered_count", "total_cases"]

bp = Blueprint("gradcam", __name__, url_prefix="/gradcam")

# Filled in by register_gradcam_study() so the study shares the host app's styling, data dir and safe writer.
_ctx: dict[str, Any] = {}


def _data_dir() -> Path:
    return _ctx["data_dir"]


def responses_path() -> Path:
    return _data_dir() / "gradcam_reader_responses.jsonl"


def session_log_path() -> Path:
    return _data_dir() / "gradcam_reader_session_log.csv"


def sessions_path() -> Path:
    return _data_dir() / "gradcam_reader_sessions.json"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def display_class(label: str) -> str:
    return re.sub(r"^[\d.]+", "", label).strip() or label


def condition_name(label: str) -> tuple[str, str | None]:
    match = re.match(r"^(\d+(?:\.\d+)?)\.", label)
    if match and match.group(1) in CONDITION_NAMES:
        return CONDITION_NAMES[match.group(1)]
    return display_class(label), None


def reader_key(contact: str) -> str:
    return contact.strip().lower()


# ---------- study data ----------


@lru_cache(maxsize=None)
def cases() -> list[dict[str, Any]]:
    """Cases in the fixed, shuffled display order shared by all readers."""
    with BLINDING_KEY_CSV.open(newline="", encoding="utf-8") as handle:
        blinding = {row["case"]: row for row in csv.DictReader(handle)}
    rows = []
    with SELECTED_CASES_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = blinding.get(row["case"])
            if key is None:
                continue
            # Image files are named case_NN_<class with punctuation replaced>; match on the case prefix.
            matches = sorted((GRADCAM_DIR / "input").glob(f"{row['case']}_*.png"))
            stem = matches[0].stem if matches else row["case"]
            rows.append(
                {
                    "case_id": row["case"],
                    "class": row["class"],
                    "label": condition_name(row["class"])[0],
                    "category": condition_name(row["class"])[1],
                    "file_stem": stem,
                    "letters": {letter: key[f"Model {letter}"] for letter in MODEL_LETTERS},
                }
            )
    random.Random(CASE_ORDER_SEED).shuffle(rows)
    for position, row in enumerate(rows, start=1):
        row["position"] = position
    return rows


def case_at(position: int) -> dict[str, Any] | None:
    items = cases()
    return items[position - 1] if 1 <= position <= len(items) else None


def case_by_id(case_id: str) -> dict[str, Any] | None:
    return next((case for case in cases() if case["case_id"] == case_id), None)


def image_path(case: dict[str, Any], letter: str | None, kind: str) -> Path:
    filename = f"{case['file_stem']}.png"
    if letter is None:
        return GRADCAM_DIR / "input" / filename
    return GRADCAM_DIR / case["letters"][letter] / kind / filename


# ---------- storage ----------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip().strip("\x00")
            if not text:
                continue
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError:
                _ctx["logger"].error("Skipping invalid line in %s", path)
                continue
            if isinstance(loaded, dict):
                rows.append(loaded)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _ctx["atomic_write_text"](path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def load_readers() -> dict[str, dict[str, Any]]:
    path = sessions_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        _ctx["logger"].error("Invalid JSON in %s", path)
        return {}


def save_readers(readers: dict[str, dict[str, Any]]) -> None:
    _ctx["atomic_write_text"](sessions_path(), json.dumps(readers, indent=2))


def reader_responses(reader_id: str) -> dict[str, dict[str, Any]]:
    return {row["case_id"]: row for row in read_jsonl(responses_path()) if row.get("reader_id") == reader_id}


def upsert_response(response: dict[str, Any]) -> None:
    with _ctx["lock"]:
        rows = [
            row
            for row in read_jsonl(responses_path())
            if (row.get("reader_id"), row.get("case_id")) != (response["reader_id"], response["case_id"])
        ]
        rows.append(response)
        write_jsonl(responses_path(), rows)


def log_event(event: str, reader: dict[str, Any], **extra: Any) -> None:
    row = {
        "timestamp": now(),
        "event": event,
        "reader_id": reader.get("reader_id", ""),
        "reader_name": reader.get("reader_name", ""),
        "contact": reader.get("contact", ""),
        "total_cases": len(cases()),
        **extra,
    }
    with _ctx["lock"]:
        path = session_log_path()
        rows = []
        if path.exists():
            with path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        rows.append(row)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=SESSION_LOG_FIELDS, quoting=csv.QUOTE_ALL, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: str(item.get(key, "")) for key in SESSION_LOG_FIELDS} for item in rows)
        _ctx["atomic_write_text"](path, buffer.getvalue())


def current_reader() -> dict[str, Any] | None:
    reader_id = browser_session.get("gradcam_reader_id", "")
    return load_readers().get(reader_id) if reader_id else None


def first_unanswered(answered: dict[str, Any]) -> int:
    for case in cases():
        if case["case_id"] not in answered:
            return case["position"]
    return len(cases())


# ---------- templates ----------

GRADCAM_CSS = """
.gc-shell { min-height: 100vh; display: grid; grid-template-columns: 260px 1fr; }
.gc-board { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }
.gc-question { font-size: 15px; font-weight: 650; margin: 0 0 4px; }
.gc-input-row { display: grid; grid-template-columns: minmax(220px, 340px) 1fr; gap: 18px; align-items: start; }
.gc-input-img { width: 100%; border-radius: 6px; border: 1px solid var(--line); display: block; background: #000; }
.gc-maps { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
.gc-card { border: 2px solid var(--line); border-radius: 8px; padding: 8px; background: var(--panel); cursor: pointer; display: block; }
.gc-card:hover { border-color: #9fb3c8; }
.gc-card-title { font-weight: 700; font-size: 14px; margin-bottom: 6px; display: flex; align-items: center; }
.gc-card img { width: 100%; border-radius: 4px; display: block; background: #000; }
.gc-card .heatmap { display: none; }
body.show-heatmap .gc-card .heatmap { display: block; }
body.show-heatmap .gc-card .overlay { display: none; }
.gc-toggle { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.gc-toggle button { border: 0; background: #fff; padding: 6px 12px; cursor: pointer; font: inherit; font-size: 13px; }
.gc-toggle button.active { background: var(--accent); color: #fff; }
.gc-form-row { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-start; margin-top: 14px; }
.gc-inline { display: flex; gap: 8px; align-items: center; }
.gc-inline label { margin: 0; font-weight: 500; display: inline-flex; gap: 6px; align-items: center; }
.gc-card input, .gc-inline input { width: auto; padding: 0; margin: 0; flex: none; }
.gc-card-title { justify-content: space-between; }
.gc-card.ranked { border-color: var(--accent); background: var(--accent-soft); }
.gc-rank { min-width: 28px; height: 28px; border-radius: 50%; border: 2px dashed var(--line); color: var(--muted); display: inline-flex; align-items: center; justify-content: center; font-weight: 750; font-size: 13px; }
.gc-card.ranked .gc-rank { border: 0; background: var(--accent); color: #fff; }
.gc-rank-summary { margin-top: 12px; font-size: 14px; color: var(--muted); display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.gc-rank-summary strong { color: var(--ink); }
.gc-link-btn { border: 1px solid var(--line); background: #fff; border-radius: 6px; padding: 4px 10px; cursor: pointer; font: inherit; font-size: 13px; }
a.btn { display: inline-block; font-size: 14px; text-align: center; }
.btn:disabled { opacity: 0.55; cursor: not-allowed; }
.gc-error { background: var(--warn); border: 1px solid var(--warn-line); border-radius: 6px; padding: 8px 12px; margin-bottom: 12px; }
@media (max-width: 1100px) { .gc-maps { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 760px) {
  .gc-shell { grid-template-columns: 1fr; }
  .gc-shell .sidebar { position: static; height: auto; }
  .gc-input-row { grid-template-columns: 1fr; }
  .gc-maps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

BASE_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ title }}</title>
  <style>{{ css }}{{ gradcam_css }}</style>
</head>
<body>
{{ body|safe }}
<script>
function setMapView(kind) {
  document.body.classList.toggle("show-heatmap", kind === "heatmap");
  document.querySelectorAll("[data-map-view]").forEach((b) => b.classList.toggle("active", b.dataset.mapView === kind));
  try { localStorage.setItem("gradcamMapView", kind); } catch (e) {}
}
function setupRanking() {
  const input = document.querySelector('input[name="ranking"]');
  if (!input) return;
  const cards = Array.from(document.querySelectorAll(".gc-card[data-letter]"));
  const total = cards.length;
  let order = input.value ? input.value.split(",").filter(Boolean) : [];
  const summary = document.querySelector("[data-rank-summary]");
  const submit = document.querySelector('button[value="save_next"]');
  function render() {
    input.value = order.join(",");
    cards.forEach((card) => {
      const position = order.indexOf(card.dataset.letter);
      card.classList.toggle("ranked", position >= 0);
      card.querySelector(".gc-rank").textContent = position >= 0 ? String(position + 1) : "";
    });
    if (summary) {
      summary.innerHTML = order.length
        ? order.map((letter, i) => `${i + 1}. <strong>Model ${letter}</strong>`).join(" &nbsp;&rsaquo;&nbsp; ")
        : "No maps ranked yet. Click the best map first.";
    }
    const remaining = total - order.length;
    if (submit) {
      submit.disabled = remaining > 0;
      submit.textContent = remaining > 0 ? `Rank ${remaining} more map${remaining === 1 ? "" : "s"}` : "Save and next";
    }
  }
  cards.forEach((card) => card.addEventListener("click", () => {
    const letter = card.dataset.letter;
    const position = order.indexOf(letter);
    if (position >= 0) {
      order = order.slice(0, position);  // un-ranking a map also clears every rank after it
    } else {
      order.push(letter);
      if (order.length === total - 1) {
        // Only one map left: it is automatically the worst.
        const last = cards.map((c) => c.dataset.letter).find((l) => !order.includes(l));
        if (last) order.push(last);
      }
    }
    render();
  }));
  const clear = document.querySelector("[data-rank-clear]");
  if (clear) clear.addEventListener("click", () => { order = []; render(); });
  render();
}
document.addEventListener("DOMContentLoaded", function () {
  setupRanking();
  let saved = "overlay";
  try { saved = localStorage.getItem("gradcamMapView") || "overlay"; } catch (e) {}
  if (document.querySelector("[data-map-view]")) setMapView(saved);
  const timer = document.querySelector('input[name="review_time_seconds"]');
  const display = document.querySelector("[data-review-timer-value]");
  if (timer) {
    const start = performance.now();
    const tick = () => {
      const s = Math.floor((performance.now() - start) / 1000);
      timer.value = String(s);
      if (display) display.textContent = String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
    };
    tick();
    setInterval(tick, 1000);
    document.querySelectorAll("form").forEach((f) => f.addEventListener("submit", tick));
  }
});
</script>
</body>
</html>
"""

PROFILE_BODY = """
<div class="profile-wrap">
  <div class="topbar">
    <div>
      <h1 class="title">Grad-CAM Reader Study</h1>
      <div class="subtitle">For each fundus image, choose the activation map that best highlights the region relevant to the diagnosis.</div>
    </div>
    <a class="btn secondary" href="{{ url_for('study_select') }}">All studies</a>
  </div>
  <form class="profile-card" method="post" action="{{ url_for('gradcam.start') }}">
    <div class="panel-title">Reader details</div>
    <div class="profile-grid">
      <div class="field"><label>Doctor name</label><input name="reader_name" required></div>
      <div class="field"><label>Designation</label><input name="designation" required></div>
      <div class="field"><label>Years of experience</label><input name="years_experience" type="number" min="0" max="70" value="0"></div>
      <div class="field">
        <label>Email</label>
        <input name="contact" type="email" required>
        <div class="help-text">(Use the same email to continue where you left off.)</div>
      </div>
    </div>
    <button class="btn" type="submit">Continue</button>
  </form>
</div>
"""

CASE_BODY = """
<div class="gc-shell shell">
  <aside class="sidebar">
    <div class="brand">Grad-CAM Reader Study</div>
    <div class="brand-sub">{{ reader.reader_name }} &middot; {{ answered_count }} / {{ total }} answered</div>
    <div class="gc-board case-board">
      {% for item in board %}
        <a class="case-cell{% if item.saved %} saved{% endif %}{% if item.position == case.position %} active{% endif %}"
           href="{{ url_for('gradcam.case_view', position=item.position) }}">{{ item.position }}</a>
      {% endfor %}
    </div>
    <div class="case-legend">
      <span class="legend-item"><span class="legend-swatch saved"></span>Saved</span>
    </div>
    <div style="margin-top:18px; display:grid; gap:8px;">
      <a class="btn secondary" href="{{ url_for('study_select') }}">All studies</a>
    </div>
  </aside>
  <main class="main">
    <div class="topbar">
      <div>
        <div class="title">Case {{ case.position }} of {{ total }}</div>
        <div class="subtitle">Diagnosis: <strong>{{ case.label }}</strong>{% if case.category %} &middot; Category: {{ case.category }}{% endif %}</div>
      </div>
      <div class="timer-box"><div class="timer-label">Review time</div><div class="timer-value" data-review-timer-value>00:00</div></div>
    </div>
    {% if error %}<div class="gc-error">{{ error }}</div>{% endif %}
    {% if saved %}<div class="note saved">Saved answer loaded. You can change it and save again.</div>{% endif %}
    <form method="post" action="{{ url_for('gradcam.save') }}">
      <input type="hidden" name="case_id" value="{{ case.case_id }}">
      <input type="hidden" name="review_time_seconds" value="0">
      <input type="hidden" name="ranking" value="{{ saved.ranking_letters if saved else '' }}">
      <div class="panel">
        <div class="gc-input-row">
          <div>
            <div class="panel-title">Input image</div>
            <a href="{{ url_for('gradcam.image', case_id=case.case_id, letter='input', kind='overlay') }}" target="_blank">
              <img class="gc-input-img" src="{{ url_for('gradcam.image', case_id=case.case_id, letter='input', kind='overlay') }}" alt="Input fundus image">
            </a>
          </div>
          <div>
            <p class="gc-question">Rank the activation maps by how well they highlight the region relevant to "{{ case.label }}".</p>
            <div class="panel-description">Click the <strong>best</strong> map first, then the next best, and so on; the last one is filled in for you. Click a ranked map again to undo it and every rank after it. Maps are normalised per image and per model, so compare <em>where</em> each model looks, not how strong the colour is. Red = high attention, blue = low.</div>
            <div style="margin-top:12px" class="gc-toggle">
              <button type="button" data-map-view="overlay" onclick="setMapView('overlay')">Overlay</button>
              <button type="button" data-map-view="heatmap" onclick="setMapView('heatmap')">Heatmap only</button>
            </div>
          </div>
        </div>
      </div>
      <div class="panel" style="margin-top:14px">
        <div class="gc-maps">
          {% for letter in letters %}
          <div class="gc-card" data-letter="{{ letter }}" role="button" tabindex="0">
            <div class="gc-card-title"><span>Model {{ letter }}</span><span class="gc-rank"></span></div>
            <img class="overlay" loading="lazy" src="{{ url_for('gradcam.image', case_id=case.case_id, letter=letter, kind='overlay') }}" alt="Model {{ letter }} overlay">
            <img class="heatmap" loading="lazy" src="{{ url_for('gradcam.image', case_id=case.case_id, letter=letter, kind='heatmap') }}" alt="Model {{ letter }} heatmap">
          </div>
          {% endfor %}
        </div>
        <div class="gc-rank-summary"><span>Your ranking:</span><span data-rank-summary></span><button type="button" class="gc-link-btn" data-rank-clear>Clear ranking</button></div>
        <div class="gc-form-row">
          <div class="field">
            <label>Confidence in your ranking</label>
            <div class="gc-inline">
              {% for level in confidence_levels %}
              <label><input type="radio" name="confidence" value="{{ level }}" required {% if saved and saved.confidence == level %}checked{% endif %}>{{ level|capitalize }}</label>
              {% endfor %}
            </div>
          </div>
          <div class="field">
            <label>Optional</label>
            <div class="gc-inline">
              <label><input type="checkbox" name="none_relevant" value="1" {% if saved and saved.none_relevant %}checked{% endif %}>None of the maps highlight the clinically relevant region</label>
            </div>
          </div>
        </div>
        <div class="field" style="margin-top:10px">
          <label>Comments (optional)</label>
          <textarea name="comments" rows="2">{{ saved.comments if saved else '' }}</textarea>
        </div>
        <div class="actions">
          {% if case.position > 1 %}<a class="btn secondary" href="{{ url_for('gradcam.case_view', position=case.position - 1) }}">Previous</a>{% endif %}
          <button class="btn" type="submit" name="action" value="save_next">Save and next</button>
          {% if case.position < total %}<a class="btn secondary" href="{{ url_for('gradcam.case_view', position=case.position + 1) }}">Skip</a>{% endif %}
        </div>
      </div>
    </form>
  </main>
</div>
"""

DONE_BODY = """
<div class="profile-wrap">
  <div class="topbar">
    <div>
      <h1 class="title">Thank you, {{ reader.reader_name }}</h1>
      <div class="subtitle">You have answered all {{ total }} cases. You can still go back and change any answer.</div>
    </div>
  </div>
  <div class="actions">
    <a class="btn" href="{{ url_for('gradcam.case_view', position=1) }}">Review answers</a>
    <a class="btn secondary" href="{{ url_for('study_select') }}">All studies</a>
  </div>
</div>
"""

LOGS_BODY = """
<div class="logs-wrap" style="padding:24px">
  <div class="topbar">
    <div>
      <h1 class="title">Grad-CAM Reader Study Logs</h1>
      <div class="subtitle">Unblinded results. This page is only available by opening the /gradcam/logs URL directly.</div>
    </div>
    <a class="btn" href="{{ url_for('gradcam.download_logs') }}">Download CSV</a>
  </div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">Responses</div><div class="metric-value">{{ rows|length }}</div></div>
    <div class="metric"><div class="metric-label">Readers</div><div class="metric-value">{{ reader_count }}</div></div>
    <div class="metric"><div class="metric-label">Cases</div><div class="metric-value">{{ total }}</div></div>
    <div class="metric"><div class="metric-label">Storage</div><div class="metric-value" style="font-size:14px">{{ storage }}</div></div>
  </div>
  <div class="panel" style="margin:16px 0">
    <div class="panel-title">Ranking summary by model (1 = best)</div>
    <table class="logs-table">
      <tr><th>Model</th><th>Mean rank</th>{% for position in positions %}<th>Ranked #{{ position }}</th>{% endfor %}</tr>
      {% for item in summary %}
      <tr><td>{{ item.model }}</td><td>{{ '%.2f'|format(item.mean_rank) if item.mean_rank is not none else '-' }}</td>{% for count in item.counts %}<td>{{ count }}</td>{% endfor %}</tr>
      {% endfor %}
    </table>
    <div class="panel-description" style="margin-top:8px">Median review time per case: {{ median_time }} s &middot; Total review time: {{ total_time }} s</div>
  </div>
  <div class="logs-table-wrap">
    <table class="logs-table">
      <tr>{% for field in fields %}<th>{{ field }}</th>{% endfor %}</tr>
      {% for row in rows %}
      <tr>{% for field in fields %}<td>{{ row.get(field, '') }}</td>{% endfor %}</tr>
      {% endfor %}
    </table>
  </div>
</div>
"""


def render(body: str, title: str = "Grad-CAM Reader Study", **context: Any) -> str:
    return render_template_string(
        BASE_HTML,
        title=title,
        css=_ctx["css"],
        gradcam_css=GRADCAM_CSS,
        body=render_template_string(body, **context),
    )


# ---------- routes ----------


@bp.get("/")
def profile() -> str:
    return render(PROFILE_BODY)


@bp.post("/start")
def start() -> Response:
    form = request.form
    contact = form.get("contact", "").strip()
    name = form.get("reader_name", "").strip()
    if not contact or not name:
        return redirect(url_for("gradcam.profile"))
    reader_id = reader_key(contact)
    with _ctx["lock"]:
        readers = load_readers()
        existing = readers.get(reader_id)
        readers[reader_id] = {
            **(existing or {"created_at": now()}),
            "reader_id": reader_id,
            "reader_name": name,
            "designation": form.get("designation", "").strip(),
            "years_experience": form.get("years_experience", "").strip(),
            "contact": contact,
            "updated_at": now(),
        }
        save_readers(readers)
    browser_session["gradcam_reader_id"] = reader_id
    answered = reader_responses(reader_id)
    log_event("resume_session" if existing else "start_session", readers[reader_id], answered_count=len(answered))
    return redirect(url_for("gradcam.resume"))


@bp.get("/resume")
def resume() -> Response:
    reader = current_reader()
    if not reader:
        return redirect(url_for("gradcam.profile"))
    answered = reader_responses(reader["reader_id"])
    if len(answered) >= len(cases()):
        return redirect(url_for("gradcam.done"))
    return redirect(url_for("gradcam.case_view", position=first_unanswered(answered)))


@bp.get("/case/<int:position>")
def case_view(position: int) -> str | Response:
    reader = current_reader()
    if not reader:
        return redirect(url_for("gradcam.profile"))
    case = case_at(position)
    if case is None:
        return redirect(url_for("gradcam.resume"))
    answered = reader_responses(reader["reader_id"])
    board = [{"position": item["position"], "saved": item["case_id"] in answered} for item in cases()]
    return render(
        CASE_BODY,
        reader=reader,
        case=case,
        board=board,
        total=len(cases()),
        answered_count=len(answered),
        saved=answered.get(case["case_id"]),
        letters=MODEL_LETTERS,
        confidence_levels=CONFIDENCE_LEVELS,
        error=request.args.get("error", ""),
    )


@bp.post("/save")
def save() -> Response:
    reader = current_reader()
    if not reader:
        return redirect(url_for("gradcam.profile"))
    form = request.form
    case = case_by_id(form.get("case_id", ""))
    if case is None:
        return Response("Invalid case id", status=400)
    ranking = [letter for letter in form.get("ranking", "").split(",") if letter]
    confidence = form.get("confidence", "")
    if sorted(ranking) != sorted(MODEL_LETTERS) or confidence not in CONFIDENCE_LEVELS:
        return redirect(url_for("gradcam.case_view", position=case["position"], error="Rank all five maps and choose your confidence before saving."))
    ranked_models = [case["letters"][letter] for letter in ranking]
    review_time = int(form.get("review_time_seconds") or 0)
    previous = reader_responses(reader["reader_id"]).get(case["case_id"], {})
    response = {
        "timestamp": now(),
        "reader_id": reader["reader_id"],
        "reader_name": reader.get("reader_name", ""),
        "designation": reader.get("designation", ""),
        "years_experience": reader.get("years_experience", ""),
        "contact": reader.get("contact", ""),
        "case_id": case["case_id"],
        "case_position": case["position"],
        "class": case["class"],
        "ranking_letters": ",".join(ranking),
        "ranking_models": " > ".join(ranked_models),
        **{f"rank_{position}_model": model for position, model in enumerate(ranked_models, start=1)},
        **{f"rank_of_{model}": position for position, model in enumerate(ranked_models, start=1)},
        "confidence": confidence,
        "none_relevant": form.get("none_relevant") == "1",
        "comments": form.get("comments", "").strip(),
        "review_time_seconds": review_time,
        "total_review_time_seconds": int(previous.get("total_review_time_seconds") or 0) + review_time,
        "save_count": int(previous.get("save_count") or 0) + 1,
        "letter_mapping_json": json.dumps(case["letters"], sort_keys=True),
    }
    upsert_response(response)
    answered = reader_responses(reader["reader_id"])
    log_event("save_response", reader, case_id=case["case_id"], case_position=case["position"], ranking_letters=",".join(ranking), review_time_seconds=review_time, answered_count=len(answered))
    if len(answered) >= len(cases()):
        return redirect(url_for("gradcam.done"))
    next_position = next(
        (item["position"] for item in cases()[case["position"]:] if item["case_id"] not in answered),
        first_unanswered(answered),
    )
    return redirect(url_for("gradcam.case_view", position=next_position))


@bp.get("/done")
def done() -> str | Response:
    reader = current_reader()
    if not reader:
        return redirect(url_for("gradcam.profile"))
    return render(DONE_BODY, reader=reader, total=len(cases()))


@bp.get("/image/<case_id>/<letter>/<kind>")
def image(case_id: str, letter: str, kind: str) -> Response:
    case = case_by_id(case_id)
    if case is None or kind not in IMAGE_KINDS or (letter != "input" and letter not in MODEL_LETTERS):
        abort(404)
    path = image_path(case, None if letter == "input" else letter, kind)
    if not path.exists():
        abort(404)
    response = send_file(path, mimetype="image/png", max_age=3600)
    return response


def response_rows() -> list[dict[str, Any]]:
    return sorted(read_jsonl(responses_path()), key=lambda row: (row.get("reader_id", ""), int(row.get("case_position") or 0)))


@bp.get("/logs")
def logs() -> str:
    rows = response_rows()
    positions = list(range(1, len(MODEL_LETTERS) + 1))
    summary = []
    for model in MODEL_NAMES:
        ranks = [int(row[f"rank_of_{model}"]) for row in rows if str(row.get(f"rank_of_{model}", "")).isdigit()]
        summary.append(
            {
                "model": model,
                "mean_rank": sum(ranks) / len(ranks) if ranks else None,
                "counts": [ranks.count(position) for position in positions],
            }
        )
    summary.sort(key=lambda item: (item["mean_rank"] is None, item["mean_rank"] or 0))
    times = sorted(int(row.get("total_review_time_seconds") or 0) for row in rows)
    return render(
        LOGS_BODY,
        title="Grad-CAM Reader Study Logs",
        rows=rows,
        fields=RESPONSE_FIELDS,
        summary=summary,
        positions=positions,
        median_time=times[len(times) // 2] if times else 0,
        total_time=sum(times),
        reader_count=len({row.get("reader_id") for row in rows}),
        total=len(cases()),
        storage=str(_data_dir()),
    )


@bp.get("/logs/download.csv")
def download_logs() -> Response:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=RESPONSE_FIELDS, quoting=csv.QUOTE_ALL, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(response_rows())
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=gradcam_reader_responses_{datetime.now():%Y%m%d-%H%M%S}.csv"},
    )


def register_gradcam_study(
    app: Flask,
    *,
    css: str,
    data_dir: Path,
    lock: threading.RLock,
    atomic_write_text: Callable[[Path, str], None],
) -> None:
    _ctx.update(css=css, data_dir=data_dir, lock=lock, atomic_write_text=atomic_write_text, logger=app.logger)
    app.register_blueprint(bp)
