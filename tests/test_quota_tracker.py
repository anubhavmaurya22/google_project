# ============================================================
# tests/test_quota_tracker.py — Tests for utils/quota_tracker.py
# ============================================================

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from datetime import date
from unittest.mock import patch


class TestLoadQuotaState:

    def test_returns_zero_if_no_file(self, tmp_path):
        from utils.quota_tracker import load_quota_state
        state = load_quota_state(str(tmp_path / "missing.json"))
        assert state["used"] == 0
        assert state["date"] == str(date.today())

    def test_loads_todays_state(self, tmp_path):
        from utils.quota_tracker import load_quota_state
        cache = str(tmp_path / "quota.json")
        data  = {"date": str(date.today()), "used": 450}
        with open(cache, "w") as f:
            json.dump(data, f)

        state = load_quota_state(cache)
        assert state["used"] == 450

    def test_resets_on_new_day(self, tmp_path):
        from utils.quota_tracker import load_quota_state
        cache = str(tmp_path / "quota.json")
        data  = {"date": "2000-01-01", "used": 9999}   # old date
        with open(cache, "w") as f:
            json.dump(data, f)

        state = load_quota_state(cache)
        assert state["used"] == 0   # reset because date changed


class TestSpendQuota:

    def test_spend_within_limit(self, tmp_path):
        from utils.quota_tracker import spend_quota
        cache = str(tmp_path / "q.json")
        result = spend_quota(100, daily_limit=10000, quota_file=cache)
        assert result is True

    def test_spend_exceeds_limit_returns_false(self, tmp_path):
        from utils.quota_tracker import spend_quota
        cache = str(tmp_path / "q.json")
        # Spend 9900 first
        spend_quota(9900, daily_limit=10000, quota_file=cache)
        # Try to spend 200 more (would exceed 10000)
        result = spend_quota(200, daily_limit=10000, quota_file=cache)
        assert result is False

    def test_accumulates_across_calls(self, tmp_path):
        from utils.quota_tracker import spend_quota, load_quota_state
        cache = str(tmp_path / "q.json")
        spend_quota(100, quota_file=cache)
        spend_quota(200, quota_file=cache)
        state = load_quota_state(cache)
        assert state["used"] == 300

    def test_spend_exactly_at_limit(self, tmp_path):
        from utils.quota_tracker import spend_quota
        cache = str(tmp_path / "q.json")
        result = spend_quota(10000, daily_limit=10000, quota_file=cache)
        assert result is True


class TestGetRemainingQuota:

    def test_full_quota_remaining_at_start(self, tmp_path):
        from utils.quota_tracker import get_remaining_quota
        cache = str(tmp_path / "q.json")
        remaining = get_remaining_quota(10000, cache)
        assert remaining == 10000

    def test_decreases_after_spending(self, tmp_path):
        from utils.quota_tracker import spend_quota, get_remaining_quota
        cache = str(tmp_path / "q.json")
        spend_quota(300, quota_file=cache)
        remaining = get_remaining_quota(10000, cache)
        assert remaining == 9700

    def test_never_negative(self, tmp_path):
        from utils.quota_tracker import get_remaining_quota, save_quota_state
        cache = str(tmp_path / "q.json")
        save_quota_state({"date": str(date.today()), "used": 99999}, cache)
        remaining = get_remaining_quota(10000, cache)
        assert remaining == 0


class TestResetQuota:

    def test_reset_zeros_used(self, tmp_path):
        from utils.quota_tracker import spend_quota, reset_quota, load_quota_state
        cache = str(tmp_path / "q.json")
        spend_quota(5000, quota_file=cache)
        reset_quota(cache)
        state = load_quota_state(cache)
        assert state["used"] == 0

    def test_reset_sets_todays_date(self, tmp_path):
        from utils.quota_tracker import reset_quota, load_quota_state
        cache = str(tmp_path / "q.json")
        reset_quota(cache)
        state = load_quota_state(cache)
        assert state["date"] == str(date.today())


class TestQuotaSummary:

    def test_returns_string(self, tmp_path):
        from utils.quota_tracker import quota_summary
        cache = str(tmp_path / "q.json")
        result = quota_summary(quota_file=cache)
        assert isinstance(result, str)
        assert "Quota" in result

    def test_shows_correct_used(self, tmp_path):
        from utils.quota_tracker import spend_quota, quota_summary
        cache = str(tmp_path / "q.json")
        spend_quota(500, quota_file=cache)
        summary = quota_summary(quota_file=cache)
        assert "500" in summary