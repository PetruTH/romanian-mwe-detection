"""
Flask app to browse golden VID simplification data.

Usage:
    pip install flask
    python scripts/golden_viewer.py
    Open http://localhost:5000
"""

import json
from pathlib import Path
from flask import Flask, render_template_string

app = Flask(__name__)

JSONL_PATH = (
    Path(__file__).resolve().parent.parent
    / "outputs" / "vid_golden" / "golden_vid_simplifications.jsonl"
)

# ── Load data once at startup ────────────────────────────────────────────

def load_data():
    entries = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))

    # Group by sample_id
    samples = {}
    for e in entries:
        sid = e["sample_id"]
        if sid not in samples:
            samples[sid] = {
                "sample_id": sid,
                "original_sentence": e["original_sentence"],
                "vid_expression": e["vid_expression"],
                "vid_lemmas": e["vid_lemmas"],
                "version": e.get("version", ""),
                "split": e.get("split", ""),
                "variants": [],
                "all_generations": e.get("all_generations", {}),
                "all_evaluations": e.get("all_evaluations", {}),
            }
        samples[sid]["variants"].append({
            "rank": e["variant_rank"],
            "simplified_sentence": e["simplified_sentence"],
            "replacement_text": e["replacement_text"],
            "source_model": e["source_model"],
            "avg_semantic": e["avg_semantic"],
            "avg_grammaticality": e["avg_grammaticality"],
            "avg_simplification": e["avg_simplification"],
            "avg_fluency": e["avg_fluency"],
            "avg_overall": e["avg_overall"],
            "evaluator_consensus": e["evaluator_consensus"],
        })

    sample_list = list(samples.values())
    sample_list.sort(key=lambda s: s["sample_id"])
    return sample_list


DATA = load_data()

# ── HTML Template ────────────────────────────────────────────────────────

TEMPLATE = """
<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="utf-8">
<title>Golden VID Simplifications</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #f5f5f5; color: #222; }
  .topbar { background: #1a1a2e; color: #fff; padding: 16px 24px; display: flex; align-items: center; gap: 20px; position: sticky; top: 0; z-index: 10; }
  .topbar h1 { font-size: 18px; font-weight: 600; }
  .topbar .nav { display: flex; gap: 8px; align-items: center; }
  .topbar a, .topbar span { color: #fff; text-decoration: none; padding: 6px 14px; border-radius: 6px; font-size: 14px; }
  .topbar a:hover { background: rgba(255,255,255,0.15); }
  .topbar .current { background: rgba(255,255,255,0.2); font-weight: 600; }
  .topbar .counter { margin-left: auto; font-size: 13px; opacity: 0.7; }
  .container { max-width: 900px; margin: 24px auto; padding: 0 16px; }
  .card { background: #fff; border-radius: 12px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); margin-bottom: 20px; overflow: hidden; }
  .card-header { background: #16213e; color: #fff; padding: 14px 20px; display: flex; justify-content: space-between; align-items: center; }
  .card-header .sid { font-weight: 700; font-size: 16px; }
  .card-header .meta { font-size: 12px; opacity: 0.7; }
  .section { padding: 16px 20px; border-bottom: 1px solid #eee; }
  .section:last-child { border-bottom: none; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; color: #888; margin-bottom: 4px; font-weight: 600; }
  .sentence { font-size: 15px; line-height: 1.6; }
  .vid-highlight { background: #ffe0b2; padding: 2px 4px; border-radius: 3px; font-weight: 600; }
  .replacement { background: #c8e6c9; padding: 2px 4px; border-radius: 3px; font-weight: 600; }
  .variant { background: #f8f9fa; border-radius: 8px; padding: 14px 16px; margin-bottom: 10px; border-left: 4px solid #4caf50; }
  .variant.rank-2 { border-left-color: #2196f3; }
  .variant.rank-3 { border-left-color: #ff9800; }
  .variant-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  .variant-rank { font-weight: 700; font-size: 14px; }
  .variant-model { font-size: 12px; color: #666; background: #e8e8e8; padding: 2px 8px; border-radius: 10px; }
  .scores { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 8px; }
  .score-badge { font-size: 12px; padding: 3px 8px; border-radius: 6px; background: #e8f5e9; }
  .score-badge.overall { background: #1a1a2e; color: #fff; font-weight: 700; }
  .gen-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .gen-table th { text-align: left; padding: 6px 10px; background: #f0f0f0; font-weight: 600; font-size: 11px; text-transform: uppercase; }
  .gen-table td { padding: 6px 10px; border-top: 1px solid #eee; }
  .eval-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .eval-item { font-size: 12px; padding: 8px 10px; background: #fafafa; border-radius: 6px; border: 1px solid #eee; }
  .eval-item .pair { font-weight: 600; color: #333; margin-bottom: 4px; }
  .eval-item .escores { color: #666; }
  .eval-item .reasoning { color: #888; font-style: italic; margin-top: 4px; font-size: 11px; }
  details summary { cursor: pointer; font-size: 13px; color: #666; padding: 4px 0; }
  details summary:hover { color: #333; }
  .keyboard-hint { font-size: 12px; opacity: 0.5; }
</style>
</head>
<body>

<div class="topbar">
  <h1>Golden VID Viewer</h1>
  <div class="nav">
    {% if idx > 0 %}
      <a href="/sample/{{ idx - 1 }}">&larr; Prev</a>
    {% endif %}
    <span class="current">{{ sample.sample_id }}</span>
    {% if idx < total - 1 %}
      <a href="/sample/{{ idx + 1 }}">Next &rarr;</a>
    {% endif %}
  </div>
  <span class="counter">{{ idx + 1 }} / {{ total }} samples &nbsp; <span class="keyboard-hint">(← → keys)</span></span>
</div>

<div class="container">
  <!-- Original -->
  <div class="card">
    <div class="card-header">
      <span class="sid">{{ sample.sample_id }}</span>
      <span class="meta">v{{ sample.version }} · {{ sample.split }}</span>
    </div>
    <div class="section">
      <div class="label">Original Sentence</div>
      <div class="sentence">{{ original_highlighted | safe }}</div>
    </div>
    <div class="section">
      <div class="label">VID Expression → Lemma</div>
      <div class="sentence"><span class="vid-highlight">{{ sample.vid_expression }}</span> → {{ sample.vid_lemmas }}</div>
    </div>
  </div>

  <!-- Variants -->
  <div class="card">
    <div class="section">
      <div class="label">Golden Variants ({{ sample.variants | length }})</div>
      {% for v in sample.variants %}
      <div class="variant rank-{{ v.rank }}">
        <div class="variant-header">
          <span class="variant-rank">#{{ v.rank }}</span>
          <span class="variant-model">{{ v.source_model }}</span>
        </div>
        <div class="sentence" style="margin-bottom:6px">{{ v.simplified_sentence }}</div>
        <div style="font-size:13px">Replacement: <span class="replacement">{{ v.replacement_text }}</span></div>
        <div class="scores">
          <span class="score-badge overall">Overall: {{ v.avg_overall }}</span>
          <span class="score-badge">Semantic: {{ v.avg_semantic }}</span>
          <span class="score-badge">Grammar: {{ v.avg_grammaticality }}</span>
          <span class="score-badge">Simplif: {{ v.avg_simplification }}</span>
          <span class="score-badge">Fluency: {{ v.avg_fluency }}</span>
          <span class="score-badge">Consensus: {{ v.evaluator_consensus }}</span>
        </div>
      </div>
      {% endfor %}
    </div>
  </div>

  <!-- All Generations (collapsible) -->
  {% if sample.all_generations %}
  <div class="card">
    <div class="section">
      <details>
        <summary>All Model Generations ({{ sample.all_generations | length }})</summary>
        <table class="gen-table" style="margin-top:8px">
          <tr><th>Model</th><th>Simplified</th><th>Replacement</th></tr>
          {% for model, gen in sample.all_generations.items() %}
          <tr>
            <td>{{ model }}</td>
            <td>{{ gen.simplified_sentence }}</td>
            <td><span class="replacement">{{ gen.replacement_text }}</span></td>
          </tr>
          {% endfor %}
        </table>
      </details>
    </div>
  </div>
  {% endif %}

  <!-- All Evaluations (collapsible) -->
  {% if sample.all_evaluations %}
  <div class="card">
    <div class="section">
      <details>
        <summary>Cross-Evaluations ({{ sample.all_evaluations | length }})</summary>
        <div class="eval-grid" style="margin-top:8px">
          {% for pair, ev in sample.all_evaluations.items() %}
          <div class="eval-item">
            <div class="pair">{{ pair }}</div>
            <div class="escores">
              Sem: {{ ev.semantic_equivalence }} · Gram: {{ ev.grammaticality }} · Simp: {{ ev.simplification_quality }} · Flu: {{ ev.fluency }}
            </div>
            {% if ev.reasoning %}
            <div class="reasoning">{{ ev.reasoning }}</div>
            {% endif %}
          </div>
          {% endfor %}
        </div>
      </details>
    </div>
  </div>
  {% endif %}
</div>

<script>
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowLeft' && {{ idx }} > 0)
    window.location = '/sample/{{ idx - 1 }}';
  if (e.key === 'ArrowRight' && {{ idx }} < {{ total - 1 }})
    window.location = '/sample/{{ idx + 1 }}';
});
</script>
</body>
</html>
"""

# ── Routes ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_sample(0)


@app.route("/sample/<int:idx>")
def sample_view(idx):
    return render_sample(idx)


def render_sample(idx):
    idx = max(0, min(idx, len(DATA) - 1))
    sample = DATA[idx]

    # Highlight VID in original sentence
    original = sample["original_sentence"]
    vid = sample["vid_expression"]
    if vid in original:
        original_highlighted = original.replace(
            vid, f'<span class="vid-highlight">{vid}</span>', 1
        )
    else:
        original_highlighted = original

    return render_template_string(
        TEMPLATE,
        sample=sample,
        idx=idx,
        total=len(DATA),
        original_highlighted=original_highlighted,
    )


if __name__ == "__main__":
    print(f"Loaded {len(DATA)} samples from {JSONL_PATH}")
    print(f"Open http://localhost:5000")
    app.run(debug=True, port=5000)
