# ============================================================
# tests/test_report.py — Tests for utils/report.py
# ============================================================

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


def _write_matches(tmp_path, matches, extra=None):
    data = {
        "input_embedding_dims": 512,
        "candidates_checked":   20,
        "matches_found":        len(matches),
        "threshold_high":       0.90,
        "threshold_medium":     0.80,
        "matches":              matches,
    }
    if extra:
        data.update(extra)
    path = str(tmp_path / "matches.json")
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def _high_match():
    return {
        "platform":    "YouTube",
        "url":         "https://youtube.com/watch?v=abc",
        "title":       "Stolen Sports Video",
        "score":       0.9534,
        "match_level": "High",
        "channel_name": "PirateChan",
        "publish_date": "2024-04-01T00:00:00Z",
        "thumbnail_url": "",
    }


def _medium_match():
    return {
        "platform":    "Instagram",
        "url":         "https://www.instagram.com/p/xyz/",
        "title":       "#cricket highlights clip",
        "score":       0.8412,
        "match_level": "Medium",
        "channel_name": "",
        "publish_date": "2024-03-20T00:00:00Z",
        "thumbnail_url": "",
    }


class TestGenerateHtmlReport:

    def test_creates_html_file(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match()])
        out          = str(tmp_path / "report.html")
        result       = generate_html_report(matches_file, out)
        assert os.path.exists(result)

    def test_html_contains_match_title(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match()])
        out          = str(tmp_path / "report.html")
        generate_html_report(matches_file, out)
        with open(out) as f:
            content = f.read()
        assert "Stolen Sports Video" in content

    def test_html_contains_platform(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match(), _medium_match()])
        out          = str(tmp_path / "report.html")
        generate_html_report(matches_file, out)
        with open(out) as f:
            content = f.read()
        assert "YouTube"   in content
        assert "Instagram" in content

    def test_html_contains_score(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match()])
        out          = str(tmp_path / "report.html")
        generate_html_report(matches_file, out)
        with open(out) as f:
            content = f.read()
        assert "0.9534" in content

    def test_empty_matches_still_generates(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [])
        out          = str(tmp_path / "report.html")
        result       = generate_html_report(matches_file, out)
        assert os.path.exists(result)
        with open(result) as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content

    def test_missing_matches_file_returns_empty(self, tmp_path):
        from utils.report import generate_html_report
        result = generate_html_report(
            str(tmp_path / "nonexistent.json"),
            str(tmp_path / "out.html"),
        )
        assert result == ""

    def test_html_shows_candidate_count(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match()])
        out          = str(tmp_path / "report.html")
        generate_html_report(matches_file, out)
        with open(out) as f:
            content = f.read()
        assert "20" in content   # candidates_checked

    def test_report_is_valid_html(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match(), _medium_match()])
        out          = str(tmp_path / "report.html")
        generate_html_report(matches_file, out)
        with open(out) as f:
            content = f.read()
        assert content.startswith("<!DOCTYPE html>")
        assert "</html>" in content

    def test_both_match_levels_in_report(self, tmp_path):
        from utils.report import generate_html_report
        matches_file = _write_matches(tmp_path, [_high_match(), _medium_match()])
        out          = str(tmp_path / "report.html")
        generate_html_report(matches_file, out)
        with open(out) as f:
            content = f.read()
        assert "High" in content
        assert "Medium" in content