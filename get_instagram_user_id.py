#!/usr/bin/env python3
# ============================================================
# get_instagram_user_id.py — Find your Instagram Business account ID
# ============================================================
# Run this ONCE to find the INSTAGRAM_USER_ID you need in config.py:
#
#   python get_instagram_user_id.py
#
# Then copy the ID into utils/config.py:
#   INSTAGRAM_USER_ID = "123456789"
# ============================================================

import sys
import os
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.config import INSTAGRAM_ACCESS_TOKEN, GRAPH_API_BASE

print("\n=== Instagram Account ID Finder ===\n")

if not INSTAGRAM_ACCESS_TOKEN or INSTAGRAM_ACCESS_TOKEN == "None":
    print("ERROR: INSTAGRAM_ACCESS_TOKEN not set in utils/config.py")
    sys.exit(1)

token = INSTAGRAM_ACCESS_TOKEN

# Step 1: Verify token + get basic info
print("Step 1: Verifying token...")
try:
    r = requests.get(
        f"{GRAPH_API_BASE}/me",
        params={"fields": "id,name,email", "access_token": token},
        timeout=15,
    )
    data = r.json()
    if "error" in data:
        print(f"  ERROR: {data['error'].get('message', 'Unknown error')}")
        print("  Your token may be expired. Get a new one from:")
        print("  https://developers.facebook.com/tools/explorer/")
        sys.exit(1)
    print(f"  Facebook user: {data.get('name', 'Unknown')}  (ID: {data.get('id')})")
except Exception as e:
    print(f"  Connection error: {e}")
    sys.exit(1)

# Step 2: Get linked Facebook Pages
print("\nStep 2: Finding linked Facebook Pages...")
try:
    r = requests.get(
        f"{GRAPH_API_BASE}/me/accounts",
        params={"access_token": token},
        timeout=15,
    )
    pages = r.json().get("data", [])
    if not pages:
        print("  No Pages found.")
        print("  You need a Facebook Page linked to an Instagram Business account.")
        print("  Instructions: https://help.instagram.com/502981923235522")
        sys.exit(1)
    print(f"  Found {len(pages)} page(s):")
    for p in pages:
        print(f"    - {p.get('name')} (Page ID: {p.get('id')})")
except Exception as e:
    print(f"  Error: {e}")
    sys.exit(1)

# Step 3: For each page, find linked Instagram Business account
print("\nStep 3: Finding Instagram Business accounts...")
found = []
for page in pages:
    page_id    = page.get("id")
    page_name  = page.get("name")
    page_token = page.get("access_token", token)

    try:
        r = requests.get(
            f"{GRAPH_API_BASE}/{page_id}",
            params={
                "fields":       "instagram_business_account",
                "access_token": page_token,
            },
            timeout=15,
        )
        ig = r.json().get("instagram_business_account", {})
        if ig.get("id"):
            ig_id = ig["id"]
            # Get more details about this IG account
            r2 = requests.get(
                f"{GRAPH_API_BASE}/{ig_id}",
                params={
                    "fields":       "id,name,username,followers_count",
                    "access_token": page_token,
                },
                timeout=15,
            )
            ig_details = r2.json()
            found.append({
                "page":     page_name,
                "ig_id":    ig_id,
                "username": ig_details.get("username", "unknown"),
                "name":     ig_details.get("name", ""),
            })
    except Exception as e:
        print(f"    Could not check page {page_name}: {e}")

if not found:
    print("  No Instagram Business accounts found linked to your pages.")
    print("  Make sure your Instagram account is set to Business or Creator.")
    print("  Instructions: https://help.instagram.com/502981923235522")
    sys.exit(1)

print("\n" + "=" * 55)
print("  INSTAGRAM BUSINESS ACCOUNT(S) FOUND")
print("=" * 55)
for acct in found:
    print(f"\n  Page     : {acct['page']}")
    print(f"  Username : @{acct['username']}")
    print(f"  Name     : {acct['name']}")
    print(f"  ID       : {acct['ig_id']}")

print("\n" + "=" * 55)
print("  ACTION REQUIRED:")
print("=" * 55)
print(f"\n  Copy the ID above and paste it in utils/config.py:\n")
for acct in found:
    print(f'  INSTAGRAM_USER_ID = "{acct["ig_id"]}"')
print()