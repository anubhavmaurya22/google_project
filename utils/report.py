# ============================================================
# utils/report.py — HTML report generator
# ============================================================
# Generates a clean, self-contained HTML report from matches.json
# Open the output file in any browser — no server needed.
# ============================================================

import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def generate_html_report(matches_json: str = "matches.json",
                          output_html: str = "report.html") -> str:
    """
    Generate a self-contained HTML report from matches.json.

    Args:
        matches_json: Path to the matches JSON file.
        output_html:  Where to save the HTML report.

    Returns:
        Path to the generated HTML file.
    """
    if not os.path.exists(matches_json):
        logger.error(f"❌ Matches file not found: {matches_json}")
        return ""

    with open(matches_json) as f:
        data = json.load(f)

    matches   = data.get("matches", [])
    high      = [m for m in matches if m.get("match_level") == "High"]
    medium    = [m for m in matches if m.get("match_level") == "Medium"]
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def match_rows(match_list):
        if not match_list:
            return "<tr><td colspan='6' style='text-align:center;color:#888;padding:24px'>No matches in this category</td></tr>"
        rows = ""
        for m in match_list:
            level  = m.get("match_level", "")
            score  = m.get("score", 0)
            color  = "#dc2626" if level == "High" else "#d97706"
            badge  = f'<span style="background:{color};color:#fff;padding:2px 10px;border-radius:20px;font-size:12px;font-weight:600">{level}</span>'
            url    = m.get("url") or m.get("video_url", "#")
            thumb  = m.get("thumbnail_url", "")
            thumb_html = f'<img src="{thumb}" style="width:80px;height:45px;object-fit:cover;border-radius:4px" onerror="this.style.display=\'none\'">' if thumb else "—"
            rows += f"""
            <tr>
              <td>{thumb_html}</td>
              <td><a href="{url}" target="_blank" style="color:#2563eb;text-decoration:none">{m.get('title','N/A')[:60]}</a></td>
              <td>{m.get('platform','')}</td>
              <td><code style="font-size:12px">{score:.4f}</code></td>
              <td>{badge}</td>
              <td style="font-size:12px;color:#666">{m.get('channel_name','')}<br>{str(m.get('publish_date',''))[:10]}</td>
            </tr>"""
        return rows

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Piracy Detection Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: #f8fafc; color: #1e293b; padding: 32px 16px; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ font-size: 24px; font-weight: 700; margin-bottom: 4px; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 28px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
             gap: 16px; margin-bottom: 32px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
            padding: 20px; text-align: center; }}
  .card .num {{ font-size: 32px; font-weight: 700; margin-bottom: 4px; }}
  .card .lbl {{ font-size: 13px; color: #64748b; }}
  .card.red .num  {{ color: #dc2626; }}
  .card.amber .num {{ color: #d97706; }}
  .card.blue .num  {{ color: #2563eb; }}
  h2 {{ font-size: 16px; font-weight: 600; margin: 28px 0 12px;
         padding-bottom: 8px; border-bottom: 1px solid #e2e8f0; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff;
            border-radius: 10px; overflow: hidden;
            border: 1px solid #e2e8f0; font-size: 14px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 10px 14px;
         font-weight: 600; font-size: 12px; text-transform: uppercase;
         letter-spacing: .04em; color: #475569; }}
  td {{ padding: 10px 14px; border-top: 1px solid #f1f5f9; vertical-align: middle; }}
  tr:hover td {{ background: #f8fafc; }}
  .footer {{ margin-top: 40px; font-size: 12px; color: #94a3b8; text-align: center; }}
  .bar-wrap {{ background:#e2e8f0; border-radius:4px; height:8px; width:100%; margin-top:8px; }}
  .bar {{ height:8px; border-radius:4px; background:#2563eb; }}
</style>
</head>
<body>
<div class="container">

  <h1>🛡️ Sports Piracy Detection Report</h1>
  <p class="meta">Generated: {generated} &nbsp;|&nbsp;
     Input embedding: {data.get('input_embedding_dims', '?')}d &nbsp;|&nbsp;
     Thresholds: High ≥ {data.get('threshold_high', 0.90)} / Medium ≥ {data.get('threshold_medium', 0.80)}</p>

  <div class="cards">
    <div class="card blue">
      <div class="num">{data.get('candidates_checked', 0)}</div>
      <div class="lbl">Videos checked</div>
    </div>
    <div class="card red">
      <div class="num">{len(high)}</div>
      <div class="lbl">High confidence</div>
      <div class="bar-wrap"><div class="bar" style="background:#dc2626;width:{min(100, len(high)*10)}%"></div></div>
    </div>
    <div class="card amber">
      <div class="num">{len(medium)}</div>
      <div class="lbl">Medium match</div>
      <div class="bar-wrap"><div class="bar" style="background:#d97706;width:{min(100, len(medium)*10)}%"></div></div>
    </div>
    <div class="card">
      <div class="num">{data.get('matches_found', 0)}</div>
      <div class="lbl">Total matches</div>
    </div>
  </div>

  <h2>🚨 High Confidence Matches (likely piracy)</h2>
  <table>
    <thead><tr>
      <th>Thumb</th><th>Title</th><th>Platform</th>
      <th>Score</th><th>Level</th><th>Details</th>
    </tr></thead>
    <tbody>{match_rows(high)}</tbody>
  </table>

  <h2>⚠️ Medium Matches (worth reviewing)</h2>
  <table>
    <thead><tr>
      <th>Thumb</th><th>Title</th><th>Platform</th>
      <th>Score</th><th>Level</th><th>Details</th>
    </tr></thead>
    <tbody>{match_rows(medium)}</tbody>
  </table>

  <div class="footer">AI Sports Piracy Detector — report.html</div>
</div>
</body>
</html>"""

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info(f"📊 HTML report saved: {output_html}")
    return output_html