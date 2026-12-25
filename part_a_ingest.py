import json
import os
import time
import requests
from mock_api import MockTicketAPI


def _fetch_page(api, page, per_page, headers, sleep, stats):
    consecutive_failures = 0
    backoff = 1
    while True:
        if stats is not None:
            stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            if stats is not None:
                stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError("Too many consecutive timeouts")
            sleep(backoff)
            if stats is not None:
                stats["simulated_wait_seconds"] += backoff
            backoff *= 2
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"HTTP error {resp.status_code}")

        if resp.status_code == 429:
            if stats is not None:
                stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError("Too many consecutive 429 responses")
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None:
                wait_sec = int(retry_after)
            else:
                wait_sec = backoff
                backoff *= 2
            sleep(wait_sec)
            if stats is not None:
                stats["simulated_wait_seconds"] += wait_sec
            continue

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN")
    if token is None:
        token = "demo-key"

    headers = {"Authorization": f"Bearer {token}"} if token != "" else {}

    all_rows = []
    seen_ids = set()
    unique_rows = []

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False,
    }

    page = 1
    while True:
        rows = _fetch_page(api, page, per_page, headers, sleep, stats)
        if not rows:
            break

        stats["pages_with_data"] += 1
        all_rows.extend(rows)
        for r in rows:
            tid = r["ticket_id"]
            if tid not in seen_ids:
                seen_ids.add(tid)
                unique_rows.append(r)

        page += 1

    stats["raw_rows_fetched"] = len(all_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(all_rows) - len(unique_rows)

    # Call fresh MockTicketAPI() once without the header through our own error handling
    fresh_api = MockTicketAPI()
    try:
        _fetch_page(fresh_api, page=1, per_page=per_page, headers={}, sleep=sleep, stats=None)
    except RuntimeError as err:
        if "401" in str(err):
            stats["auth_failure_status"] = 401
        stats["auth_failure_retried"] = fresh_api.calls > 1

    return unique_rows, stats


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

