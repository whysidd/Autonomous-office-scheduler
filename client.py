# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
client.py — Baseline Inference Script
=======================================
Demonstrates that an LLM agent (GPT-4o via the OpenAI API) can solve all
three tasks in the autonomous_office_scheduler environment.

This script is your hackathon's "Baseline Inference" proof-of-concept.
It proves the environment is solvable and provides the grader with a
concrete agent trajectory for evaluation.

Usage
-----
    # Install dependency
    pip install openai

    # Set your key (Windows PowerShell)
    $env:OPENAI_API_KEY = "sk-..."

    # Run against a local server
    python client.py --task hard_reschedule --base-url http://localhost:8000

    # Run against Hugging Face Spaces
    python client.py --task hard_reschedule --base-url https://YOUR_HF_SPACE.hf.space

Arguments
---------
    --task        : easy_booking | medium_alarm | hard_reschedule (default: hard_reschedule)
    --base-url    : URL of the running OpenEnv server (default: http://localhost:8000)
    --max-steps   : Safety cap on agent steps (default: 20)
    --seed        : Episode seed for reproducibility (default: 42)
    --verbose     : Print full observation + reward at each step
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an autonomous office scheduling agent.

Your job is to manage a corporate calendar by issuing structured JSON actions.

## Available Commands
| command       | required fields            | purpose                              |
|---------------|----------------------------|--------------------------------------|
| LIST_EVENTS   | (none)                     | See the current calendar             |
| CREATE_EVENT  | new_event_data             | Book a new meeting                   |
| UPDATE_EVENT  | event_id + new_event_data  | Reschedule an existing meeting       |
| CANCEL_EVENT  | event_id                   | Remove a meeting                     |
| SEND_MESSAGE  | message_payload            | Notify a staff member                |
| SET_ALARM     | event_id                   | Arm a reminder for a meeting         |

## Rules
1. Always respond with a single valid JSON object — no markdown, no explanation.
2. The JSON must have a "command" key and whichever parameter keys are required.
3. Use `last_action_status` to self-correct: if it is not "success", fix your action.
4. Use the minimum number of steps — a step penalty applies.
5. Dates must be ISO-8601 with timezone: "2025-07-14T14:00:00+00:00"

## Response format (strict JSON only)
{
  "command": "CREATE_EVENT",
  "event_id": null,
  "new_event_data": {
    "event_id": "team-meeting-1400",
    "title": "Team Meeting",
    "start_time": "2025-07-14T14:00:00+00:00",
    "end_time": "2025-07-14T14:30:00+00:00",
    "attendees": ["alice@corp.com", "bob@corp.com"]
  },
  "message_payload": null
}
"""

# The "boss" contact used by the Hard task
BOSS_EMAIL = "boss@corp.com"


# ---------------------------------------------------------------------------
# Minimal OpenEnv HTTP client
# ---------------------------------------------------------------------------


class OpenEnvClient:
    """Thin wrapper around the OpenEnv REST API."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def health(self) -> Dict[str, Any]:
        r = self.session.get(f"{self.base_url}/ping", timeout=10)
        r.raise_for_status()
        return r.json()

    def reset(self, seed: int = 42, task_id: Optional[str] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"seed": seed}
        if task_id:
            payload["task_id"] = task_id
        r = self.session.post(f"{self.base_url}/reset", json=payload, timeout=15)
        r.raise_for_status()
        return r.json()

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        r = self.session.post(f"{self.base_url}/step", json=action, timeout=15)
        r.raise_for_status()
        return r.json()

    def state(self) -> Dict[str, Any]:
        r = self.session.get(f"{self.base_url}/state", timeout=10)
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Observation formatter (converts raw JSON → readable text for the LLM)
# ---------------------------------------------------------------------------


def format_observation(obs: Dict[str, Any]) -> str:
    """Convert an OfficeObservation dict into a clean text block for the LLM."""
    lines: List[str] = []

    lines.append("=== CURRENT OBSERVATION ===")
    lines.append(f"Last action status: {obs.get('last_action_status', 'no_op')}")

    calendar = obs.get("calendar", [])
    lines.append(f"\nCALENDAR ({len(calendar)} events):")
    if calendar:
        for ev in calendar:
            alarm_tag = " 🔔" if ev["event_id"] in obs.get("active_alarms", []) else ""
            lines.append(
                f"  [{ev['event_id']}] {ev['title']}"
                f"  {ev['start_time']} → {ev['end_time']}"
                f"  Attendees: {', '.join(ev['attendees'])}{alarm_tag}"
            )
    else:
        lines.append("  (empty)")

    inbox = obs.get("inbox", [])
    lines.append(f"\nINBOX ({len(inbox)} items):")
    for i, msg in enumerate(inbox):
        lines.append(f"  [{i}] {msg}")

    alarms = obs.get("active_alarms", [])
    lines.append(f"\nACTIVE ALARMS: {alarms if alarms else '(none)'}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Action parser (extracts valid JSON from LLM text output)
# ---------------------------------------------------------------------------


def parse_action(raw: str) -> Optional[Dict[str, Any]]:
    """
    Extract the first JSON object from the model's raw output string.
    Returns None if no valid JSON object is found.
    """
    # Strip markdown code fences if present
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw

    # Find the outermost { ... } block
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------


def run_agent(
    task_id: str,
    base_url: str,
    seed: int = 42,
    max_steps: int = 20,
    verbose: bool = False,
) -> None:
    """Run one full episode of the specified task with an LLM agent."""

    # ── Validate environment is reachable ─────────────────────────────
    env = OpenEnvClient(base_url)
    try:
        env.health()
        print(f"✅ Connected to environment at {base_url}")
    except Exception as exc:
        print(f"❌ Cannot reach environment server: {exc}")
        print("   Make sure the server is running: python -m server.app")
        sys.exit(1)

    # ── OpenAI client ─────────────────────────────────────────────────
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY environment variable is not set.")
        print("   Set it with:  $env:OPENAI_API_KEY = 'sk-...'  (PowerShell)")
        sys.exit(1)

    openai_client = OpenAI(api_key=api_key)

    # ── Reset episode ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  TASK: {task_id.upper().replace('_', ' ')}")
    print(f"  SEED: {seed}   MAX STEPS: {max_steps}")
    print(f"{'='*60}\n")

    response = env.reset(seed=seed, task_id=task_id)
    observation = response.get("observation", response)

    # Conversation history sent to the LLM (grows each step)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    total_reward = 0.0
    done = False
    step = 0

    # ── Episode loop ──────────────────────────────────────────────────
    while not done and step < max_steps:
        step += 1
        obs_text = format_observation(observation)

        if verbose:
            print(obs_text)
        else:
            status = observation.get("last_action_status", "no_op")
            inbox_count = len(observation.get("inbox", []))
            print(f"Step {step:02d} | status={status} | inbox={inbox_count} items")

        # Add the observation as a user turn
        messages.append({"role": "user", "content": obs_text})

        # ── LLM inference ─────────────────────────────────────────────
        try:
            completion = openai_client.chat.completions.create(
                model="gpt-4o",
                messages=messages,  # type: ignore[arg-type]
                temperature=0.0,    # deterministic for reproducibility
                max_tokens=512,
            )
            raw_action = completion.choices[0].message.content or ""
        except Exception as exc:
            print(f"❌ OpenAI API error at step {step}: {exc}")
            break

        # Add the model's response to history
        messages.append({"role": "assistant", "content": raw_action})

        if verbose:
            print(f"\n🤖 Agent action (raw):\n{raw_action}\n")

        # ── Parse + validate action ───────────────────────────────────
        action = parse_action(raw_action)
        if action is None:
            print(f"  ⚠️  Could not parse JSON from model output. Retrying...")
            # Inject a correction hint into the conversation
            messages.append({
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON. "
                    "Reply with ONLY a JSON object, no explanation."
                ),
            })
            continue

        print(f"  → Command: {action.get('command', '?')}", end="")
        if action.get("event_id"):
            print(f"  event_id={action['event_id']}", end="")
        if action.get("new_event_data"):
            ev = action["new_event_data"]
            print(f"  title='{ev.get('title', '?')}'", end="")
        if action.get("message_payload"):
            msg = action["message_payload"]
            print(f"  recipient={msg.get('recipient', '?')}", end="")
        print()

        # ── Send action to environment ────────────────────────────────
        try:
            result = env.step(action)
        except requests.HTTPError as exc:
            print(f"  ❌ Environment rejected action: {exc.response.text}")
            continue

        observation = result.get("observation", {})
        reward_data = result.get("reward", {})
        done = result.get("done", False)

        step_reward = reward_data.get("value", 0.0)
        total_reward += step_reward
        is_success = reward_data.get("is_success", False)
        breakdown = reward_data.get("breakdown", {})

        print(
            f"  ↳ reward={step_reward:.3f}  "
            f"total={total_reward:.3f}  "
            f"success={is_success}  "
            f"done={done}"
        )
        if verbose and breakdown:
            print(f"     breakdown: {breakdown}")

        if is_success:
            print(f"\n🎉 TASK COMPLETE in {step} steps! Total reward: {total_reward:.3f}")
            break

    # ── Episode summary ───────────────────────────────────────────────
    state = env.state()
    print(f"\n{'='*60}")
    print(f"  EPISODE SUMMARY")
    print(f"{'='*60}")
    print(f"  Task            : {task_id}")
    print(f"  Steps taken     : {step} / {max_steps}")
    print(f"  Total reward    : {total_reward:.4f}")
    print(f"  Solved          : {'YES ✅' if done and total_reward > 0.5 else 'NO ❌'}")
    print(f"  Calendar events : {state.get('calendar_density', '?')}")
    print(f"  Alarms armed    : {state.get('alarms_armed', '?')}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Baseline LLM agent for autonomous_office_scheduler"
    )
    parser.add_argument(
        "--task",
        choices=["easy_booking", "medium_alarm", "hard_reschedule"],
        default="hard_reschedule",
        help="Which hackathon task to run (default: hard_reschedule)",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Base URL of the running OpenEnv server",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Episode seed for reproducibility",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum steps before the episode is force-terminated",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full observations and raw model outputs",
    )

    args = parser.parse_args()

    run_agent(
        task_id=args.task,
        base_url=args.base_url,
        seed=args.seed,
        max_steps=args.max_steps,
        verbose=args.verbose,
    )
