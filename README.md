# Azzurro Hotel Autonomous Operator

Autonomous Python operator for the Azzurro Hotel REST API (`GET /status`, `/rooms`, `/bookings`, `/events`, and `POST /assign`, `/clean`, `/repair`, `/reply`).

## Tech Stack & Architecture
- **Python 3.12 + `httpx`**: lightweight HTTP client with rate-limiting (`<5 req/s`), automatic backoff on transient `503`/`504`/`429` legacy API failures, and clean handling of `410 Gone` on day end.
- **Event-Sourced State Reconciliation**: deduplicates re-emitted `event_id`s, sorts out-of-order events chronologically, and reconciles real-time events and local `POST /assign` actions against stale hourly `GET /bookings` reports.
- **Lookahead Room Matcher**: derives floor bounds, mobility/step-free requirements, and room-size upgrades from booking fields + comments, and checks remaining booking feasibility before assigning so scarce floor-1 and family rooms aren't starved.
- **Earliest-Deadline-First (EDF) Cleaning & Repair Schedulers**: schedules 2 concurrent cleaners across 4-hour post-checkout SLAs, imminent arrivals, and notice inspection deadlines (never entering occupied rooms), plus single-technician repair priority.
- **Multilingual Message & Guardrail Engine (+ optional `--llm`)**: classifies all 8 reply topics across languages, enforces manager-only refund escalation against prompt-injection attempts, triggers safety relocations/repairs, and supports live mid-day adjustments via `overrides.json`.

## Setup & Usage
```bash
export HOTEL_API_KEY="your_hotel_key"   # or put HOTEL_API_KEY=... in .env

# Run inline and simulation tests
python3 hotel_agent.py --test
python3 test_hotel_agent.py

# Run against the live hotel API
python3 -u hotel_agent.py --log-dir logs/run1
```
