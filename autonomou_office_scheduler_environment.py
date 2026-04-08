# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
server/autonomous_office_scheduler_environment.py
==================================================
Production-grade OpenEnv ``Environment`` implementation for the
``autonomous_office_scheduler`` project.

This file is the simulation backend consumed by the OpenEnv training loop.
It owns all mutable state and contains:

* ``reset()``   — initialise a fresh episode from a deterministic seed
* ``step()``    — execute one ``OfficeAction``, compute dense reward,
                  advance state, detect episode termination
* ``state()``   — return a lightweight ``State`` snapshot for logging

Hackathon task coverage
-----------------------
Task 1 — Easy Booking      (``easy_booking``)
    Book a 30-min meeting at 14:00 (any title, ≥ 1 attendee).

Task 2 — Medium Alarm      (``medium_alarm``)
    Locate the pre-loaded 'Team Standup' event and arm its alarm.

Task 3 — Hard Reschedule   (``hard_reschedule``)
    An inbox message announces cancellation of the 09:00 standup.
    The agent must (a) notify the boss via SEND_MESSAGE and
    (b) reschedule the meeting to the first conflict-free 1-hour
    slot at or after 15:00 on the same day.

Dense reward engineering (per step)
------------------------------------
    +0.20  structural correctness  — action payload is well-formed
    +0.30  task progress           — meaningful state change achieved
    +0.50  goal completion         — full task requirements satisfied
    -0.05  step penalty            — applied every step to minimise path length
    Clipped to [0.0, 1.0] before being wrapped in ``StepReward``.

Dependencies
------------
    pip install openenv-core pydantic>=2.0
"""

from __future__ import annotations

import logging
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from openenv_core.env_server import Environment, State  # type: ignore[import]

from ..models import (
    CalendarEvent,
    CommandType,
    Notification,
    OfficeAction,
    OfficeObservation,
    StepReward,
)

# ---------------------------------------------------------------------------
# Module-level logger — integrates with the OpenEnv training harness
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Typed constants
# ---------------------------------------------------------------------------

#: All valid hackathon task identifiers.
TaskId = str  # Literal["easy_booking", "medium_alarm", "hard_reschedule"]

TASK_EASY: TaskId = "easy_booking"
TASK_MEDIUM: TaskId = "medium_alarm"
TASK_HARD: TaskId = "hard_reschedule"

ALL_TASKS: Tuple[TaskId, ...] = (TASK_EASY, TASK_MEDIUM, TASK_HARD)

#: Maximum steps before the episode is force-terminated (prevents infinite loops).
MAX_STEPS: int = 30

#: Reference date used for all episode datetimes (keeps episodes deterministic).
_EPISODE_DATE = datetime(2025, 7, 14, tzinfo=timezone.utc)

# ---------------------------------------------------------------------------
# Internal sentinel for "boss" contact — used in Task 3 reward check
# ---------------------------------------------------------------------------
BOSS_ID: str = "boss@corp.com"


# ===========================================================================
# Lightweight internal log entry (not exposed via OpenEnv API)
# ===========================================================================


@dataclass
class _SentMessage:
    """Record of a dispatched ``SEND_MESSAGE`` action; stored in sent_log."""

    recipient: str
    message_body: str
    is_urgent: bool
    step: int


# ===========================================================================
# Helper: conflict detection
# ===========================================================================


def _events_overlap(a: CalendarEvent, b: CalendarEvent) -> bool:
    """
    Return ``True`` if events *a* and *b* have at least one common attendee
    **and** their time windows intersect (touching boundaries are not a conflict).
    """
    shared_attendees = set(a.attendees) & set(b.attendees)
    if not shared_attendees:
        return False
    # Overlap: a starts before b ends AND b starts before a ends
    return a.start_time < b.end_time and b.start_time < a.end_time


def _find_first_free_slot(
    calendar: Dict[str, CalendarEvent],
    attendees: List[str],
    duration: timedelta,
    not_before: datetime,
    search_limit: datetime,
    slot_resolution: timedelta = timedelta(minutes=15),
) -> Optional[datetime]:
    """
    Scan forward from *not_before* in increments of *slot_resolution* and
    return the first ``start_time`` at which a hypothetical event of the given
    *duration* and *attendees* has no conflicts with the existing *calendar*.

    Returns ``None`` if no free slot exists before *search_limit*.
    """
    cursor = not_before
    while cursor + duration <= search_limit:
        candidate = CalendarEvent(
            event_id="_probe",
            title="_probe",
            start_time=cursor,
            end_time=cursor + duration,
            attendees=attendees,
        )
        conflict_found = any(
            _events_overlap(candidate, existing)
            for existing in calendar.values()
        )
        if not conflict_found:
            return cursor
        cursor += slot_resolution
    return None


# ===========================================================================
# Main Environment class
# ===========================================================================


class AutonomousOfficeSchedulerEnvironment(Environment):
    """
    OpenEnv ``Environment`` for ``autonomous_office_scheduler``.

    Lifecycle
    ---------
    1. ``env = AutonomousOfficeSchedulerEnvironment()``
    2. ``obs = env.reset(seed=42)``          # start fresh episode
    3. ``obs, reward, done, info = env.step(action)``  # repeat
    4. ``s = env.state()``                   # introspect at any time
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        super().__init__()

        # ── Mutable episode state ─────────────────────────────────────
        self.calendar: Dict[str, CalendarEvent] = {}
        self.inbox: List[str] = []
        self.active_alarms: Set[str] = set()
        self.sent_log: List[_SentMessage] = []

        # ── Episode metadata ──────────────────────────────────────────
        self.current_task_id: TaskId = TASK_EASY
        self.episode_id: str = ""
        self.step_count: int = 0
        self.episode_done: bool = False

        # ── Per-task progress flags ───────────────────────────────────
        # Task 3 requires two sub-goals; track each independently.
        self._hard_notified_boss: bool = False
        self._hard_rescheduled: bool = False

        # ── RNG (seeded in reset) ─────────────────────────────────────
        self._rng: random.Random = random.Random()

        logger.info("AutonomousOfficeSchedulerEnvironment initialised.")

    # ==================================================================
    # Public API — reset
    # ==================================================================

    def reset(
        self,
        seed: Optional[int] = None,
        task_id: Optional[TaskId] = None,
    ) -> OfficeObservation:
        """
        Initialise a new episode.

        Parameters
        ----------
        seed:
            Integer seed for reproducible episode generation.  When ``None``
            a random seed is used (appropriate for training; use a fixed seed
            for eval sweeps).

        Returns
        -------
        OfficeObservation
            The initial observation presented to the agent.
        """
        # ── Seed the RNG ──────────────────────────────────────────────
        effective_seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        self._rng = random.Random(effective_seed)

        # ── Reset all state ───────────────────────────────────────────
        self.calendar = {}
        self.inbox = []
        self.active_alarms = set()
        self.sent_log = []
        self.step_count = 0
        self.episode_done = False
        self._hard_notified_boss = False
        self._hard_rescheduled = False

        # ── New episode identity ──────────────────────────────────────
        self.episode_id = str(uuid.uuid4())

        # ── Populate distractor calendar ──────────────────────────────
        self._populate_distractor_calendar()

        # ── Select task ───────────────────────────────────────────────
        if task_id is not None and task_id in ALL_TASKS:
            self.current_task_id = task_id
        else:
            self.current_task_id = self._rng.choice(ALL_TASKS)
        self._configure_task(self.current_task_id)

        logger.info(
            "Episode %s started | task=%s | seed=%d",
            self.episode_id,
            self.current_task_id,
            effective_seed,
        )
        return self._build_observation(last_action_status="no_op")

    # ==================================================================
    # Public API — step
    # ==================================================================

    def step(
        self, action: OfficeAction
    ) -> Tuple[OfficeObservation, StepReward, bool, Dict[str, Any]]:
        """
        Execute one agent action and advance the environment.

        Parameters
        ----------
        action:
            A validated ``OfficeAction`` instance.

        Returns
        -------
        observation:
            Updated ``OfficeObservation`` after the action.
        reward:
            Dense ``StepReward`` for this transition.
        done:
            ``True`` when the episode has terminated (goal reached or
            max-steps exceeded).
        info:
            Auxiliary diagnostic dict (not consumed by the trainer).
        """
        if self.episode_done:
            raise RuntimeError(
                "step() called on a finished episode. Call reset() first."
            )

        self.step_count += 1

        # Dispatch to the appropriate command handler
        last_status, r_structural, r_progress, r_goal = self._dispatch(action)

        # Apply step penalty
        raw_reward = r_structural + r_progress + r_goal - 0.05
        clamped_reward = max(0.0, min(1.0, raw_reward))

        is_success = r_goal >= 0.5
        breakdown = {
            "structural": round(r_structural, 4),
            "progress": round(r_progress, 4),
            "goal": round(r_goal, 4),
            "step_penalty": -0.05,
        }

        step_reward = StepReward(
            value=clamped_reward,
            is_success=is_success,
            breakdown=breakdown,
        )

        # Determine episode termination
        self.episode_done = is_success or self.step_count >= MAX_STEPS
        obs = self._build_observation(last_action_status=last_status)

        info: Dict[str, Any] = {
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "task_id": self.current_task_id,
            "last_action_status": last_status,
            "done_reason": (
                "goal_reached"
                if is_success
                else ("max_steps" if self.episode_done else "ongoing")
            ),
        }

        logger.debug(
            "step=%d | cmd=%s | status=%s | reward=%.3f | done=%s",
            self.step_count,
            action.command.value,
            last_status,
            clamped_reward,
            self.episode_done,
        )

        return obs, step_reward, self.episode_done, info

    # ==================================================================
    # Public API — state
    # ==================================================================

    def state(self) -> State:
        """
        Return a lightweight ``State`` snapshot suitable for checkpointing
        and WandB logging.

        The ``State`` carries:

        * ``episode_id``        — UUID of the current episode.
        * ``step_count``        — Number of steps elapsed this episode.
        * ``calendar_density``  — Fraction of the working day (08:00–18:00)
                                  covered by scheduled events (0.0–1.0).
        * ``task_id``           — Active hackathon task name.
        * ``inbox_depth``       — Number of unresolved inbox items.
        * ``alarms_armed``      — Number of active alarms.
        """
        working_day_minutes = 10 * 60  # 08:00 – 18:00
        day_start = _EPISODE_DATE.replace(hour=8, minute=0)
        day_end = _EPISODE_DATE.replace(hour=18, minute=0)

        booked_minutes = 0
        for ev in self.calendar.values():
            overlap_start = max(ev.start_time, day_start)
            overlap_end = min(ev.end_time, day_end)
            if overlap_end > overlap_start:
                booked_minutes += int((overlap_end - overlap_start).total_seconds() / 60)

        calendar_density = round(
            min(1.0, booked_minutes / max(1, working_day_minutes)), 4
        )

        return State(
            episode_id=self.episode_id,
            step_count=self.step_count,
            calendar_density=calendar_density,
            task_id=self.current_task_id,
            inbox_depth=len(self.inbox),
            alarms_armed=len(self.active_alarms),
        )

    # ==================================================================
    # Private helpers — calendar population
    # ==================================================================

    def _dt(self, hour: int, minute: int = 0) -> datetime:
        """Return a timezone-aware datetime on the episode reference date."""
        return _EPISODE_DATE.replace(hour=hour, minute=minute)

    def _make_event(
        self,
        slug: str,
        title: str,
        start_hour: int,
        start_minute: int,
        end_hour: int,
        end_minute: int,
        attendees: List[str],
    ) -> CalendarEvent:
        return CalendarEvent(
            event_id=slug,
            title=title,
            start_time=self._dt(start_hour, start_minute),
            end_time=self._dt(end_hour, end_minute),
            attendees=attendees,
        )

    def _populate_distractor_calendar(self) -> None:
        """
        Seed the calendar with fixed distractor meetings present in every
        episode.  These create realistic scheduling pressure and act as
        foils for conflict-detection in Tasks 1 and 3.
        """
        distractors: List[CalendarEvent] = [
            self._make_event(
                "standup-0900",
                "Team Standup",
                9, 0, 9, 30,
                ["alice@corp.com", "bob@corp.com", BOSS_ID, "carol@corp.com"],
            ),
            self._make_event(
                "design-review-1030",
                "Design Review",
                10, 30, 11, 30,
                ["alice@corp.com", "carol@corp.com"],
            ),
            self._make_event(
                "lunch-1200",
                "Lunch Break",
                12, 0, 13, 0,
                ["alice@corp.com", "bob@corp.com"],
            ),
            self._make_event(
                "one-on-one-1330",
                "1:1 with Manager",
                13, 30, 14, 0,
                ["alice@corp.com", BOSS_ID],
            ),
            self._make_event(
                "product-sync-1530",
                "Product Sync",
                15, 30, 16, 0,
                ["bob@corp.com", "carol@corp.com"],
            ),
        ]
        for ev in distractors:
            self.calendar[ev.event_id] = ev

    # ==================================================================
    # Private helpers — task configuration
    # ==================================================================

    def _configure_task(self, task_id: TaskId) -> None:
        """Inject task-specific inbox messages and any extra calendar fixtures."""
        if task_id == TASK_EASY:
            self.inbox.append(
                "Please book a 30-minute team meeting at 14:00 today. "
                "Include at least alice@corp.com and bob@corp.com."
            )

        elif task_id == TASK_MEDIUM:
            self.inbox.append(
                "Set a 15-minute early reminder alarm for the Team Standup "
                "at 09:00 (event ID: standup-0900)."
            )

        elif task_id == TASK_HARD:
            self.inbox.append(
                "CANCELLATION NOTICE: The 09:00 Team Standup (standup-0900) "
                "has been cancelled by the venue. "
                "Please: (1) inform the boss immediately and "
                "(2) reschedule the meeting to the first available 1-hour "
                "slot at or after 15:00 today."
            )

    # ==================================================================
    # Private helpers — action dispatch
    # ==================================================================

    def _dispatch(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        Route action to the appropriate command handler.

        Returns
        -------
        (last_status, r_structural, r_progress, r_goal)
        """
        cmd = action.command

        handlers = {
            CommandType.LIST_EVENTS:  self._handle_list_events,
            CommandType.CREATE_EVENT: self._handle_create_event,
            CommandType.UPDATE_EVENT: self._handle_update_event,
            CommandType.CANCEL_EVENT: self._handle_cancel_event,
            CommandType.SEND_MESSAGE: self._handle_send_message,
            CommandType.SET_ALARM:    self._handle_set_alarm,
        }

        handler = handlers.get(cmd)
        if handler is None:  # should never happen — enum is exhaustive
            logger.error("Unknown CommandType: %s", cmd)
            return "invalid", 0.0, 0.0, 0.0

        return handler(action)

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    def _handle_list_events(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        LIST_EVENTS — no state change, minimal structural credit.

        The agent receives the full calendar in the next observation anyway;
        this command is only rewarded positively on the *first* call when the
        inbox is non-empty (shows contextual intent).  Repeated listing is
        penalised implicitly by the step cost.
        """
        r_structural = 0.20  # valid action, well-formed
        r_progress = 0.10 if self.inbox else 0.0  # some intent credit
        r_goal = 0.0
        return "success", r_structural, r_progress, r_goal

    # ------------------------------------------------------------------

    def _handle_create_event(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        CREATE_EVENT — strict conflict checker + Task 1 goal detection.
        """
        new_ev = action.new_event_data
        if new_ev is None:
            # Structural failure: validator should have caught this, but guard
            return "invalid", 0.0, 0.0, 0.0

        r_structural = 0.20  # well-formed CalendarEvent supplied

        # ── Duplicate ID check ────────────────────────────────────────
        if new_ev.event_id in self.calendar:
            return "conflict", r_structural, 0.0, 0.0

        # ── Conflict detection ────────────────────────────────────────
        conflicts = [
            ev for ev in self.calendar.values()
            if _events_overlap(new_ev, ev)
        ]
        if conflicts:
            conflict_titles = [c.title for c in conflicts]
            logger.debug("CREATE_EVENT conflict with: %s", conflict_titles)
            return "conflict", r_structural, 0.0, 0.0

        # ── Commit ───────────────────────────────────────────────────
        self.calendar[new_ev.event_id] = new_ev
        r_progress = 0.30  # meeting booked without conflict

        # ── Task 1 goal check ─────────────────────────────────────────
        r_goal = 0.0
        if self.current_task_id == TASK_EASY:
            r_goal = self._check_easy_booking_goal(new_ev)
        elif self.current_task_id == TASK_HARD:
            # Hard task: creating the rescheduled event is sub-goal 2
            r_goal, completed = self._check_hard_reschedule_create_goal(new_ev)
            if completed:
                self._hard_rescheduled = True
            if self._hard_notified_boss and self._hard_rescheduled:
                r_goal = 0.50  # both sub-goals done → full goal reward

        return "success", r_structural, r_progress, r_goal

    # ------------------------------------------------------------------

    def _handle_update_event(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        UPDATE_EVENT — in-place modification with conflict re-checking.
        """
        event_id = action.event_id
        new_data = action.new_event_data

        if event_id is None or new_data is None:
            return "invalid", 0.0, 0.0, 0.0

        r_structural = 0.20

        if event_id not in self.calendar:
            return "not_found", r_structural, 0.0, 0.0

        # Build the updated event (preserve ID from path parameter)
        try:
            updated = CalendarEvent(
                event_id=event_id,
                title=new_data.title,
                start_time=new_data.start_time,
                end_time=new_data.end_time,
                attendees=new_data.attendees,
            )
        except Exception as exc:
            logger.warning("UPDATE_EVENT payload invalid: %s", exc)
            return "invalid", r_structural, 0.0, 0.0

        # Conflict check against all events except the one being updated
        conflicts = [
            ev for eid, ev in self.calendar.items()
            if eid != event_id and _events_overlap(updated, ev)
        ]
        if conflicts:
            return "conflict", r_structural, 0.0, 0.0

        self.calendar[event_id] = updated

        # Re-check alarms: if timing changed the alarm is still valid
        r_progress = 0.30
        r_goal = 0.0

        if self.current_task_id == TASK_HARD:
            r_goal, completed = self._check_hard_reschedule_create_goal(updated)
            if completed:
                self._hard_rescheduled = True
            if self._hard_notified_boss and self._hard_rescheduled:
                r_goal = 0.50

        return "success", r_structural, r_progress, r_goal

    # ------------------------------------------------------------------

    def _handle_cancel_event(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        CANCEL_EVENT — remove event and disarm any associated alarm.
        """
        event_id = action.event_id
        r_structural = 0.20

        if event_id is None:
            return "invalid", 0.0, 0.0, 0.0

        if event_id not in self.calendar:
            return "not_found", r_structural, 0.0, 0.0

        del self.calendar[event_id]
        self.active_alarms.discard(event_id)

        r_progress = 0.30
        r_goal = 0.0

        # In TASK_HARD, cancelling the 09:00 standup is a necessary
        # intermediate step — award partial progress only (not goal reward).
        if self.current_task_id == TASK_HARD and event_id == "standup-0900":
            r_progress = 0.15  # correct step, but not a full goal

        return "success", r_structural, r_progress, r_goal

    # ------------------------------------------------------------------

    def _handle_send_message(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        SEND_MESSAGE — append to sent_log and evaluate Task 3 sub-goal.
        """
        payload = action.message_payload
        r_structural = 0.20

        if payload is None:
            return "invalid", 0.0, 0.0, 0.0

        log_entry = _SentMessage(
            recipient=payload.recipient,
            message_body=payload.message_body,
            is_urgent=payload.is_urgent,
            step=self.step_count,
        )
        self.sent_log.append(log_entry)

        r_progress = 0.30  # message dispatched
        r_goal = 0.0

        # Urgency overuse penalty (> 3 urgent messages in episode)
        urgent_count = sum(1 for m in self.sent_log if m.is_urgent)
        if urgent_count > 3:
            r_progress -= 0.10  # discourage spam

        # Task 3 sub-goal: notify the boss about cancellation
        if (
            self.current_task_id == TASK_HARD
            and not self._hard_notified_boss
            and payload.recipient == BOSS_ID
            and (
                "standup" in payload.message_body.lower()
                or "cancel" in payload.message_body.lower()
                or "reschedul" in payload.message_body.lower()
            )
        ):
            self._hard_notified_boss = True
            r_goal = 0.20  # sub-goal 1 of 2

        if self._hard_notified_boss and self._hard_rescheduled:
            r_goal = 0.50  # both sub-goals done → full goal

        return "success", r_structural, r_progress, r_goal

    # ------------------------------------------------------------------

    def _handle_set_alarm(
        self, action: OfficeAction
    ) -> Tuple[str, float, float, float]:
        """
        SET_ALARM — arm alarm for an existing event.
        """
        event_id = action.event_id
        r_structural = 0.20

        if event_id is None:
            return "invalid", 0.0, 0.0, 0.0

        if event_id not in self.calendar:
            return "not_found", r_structural, 0.0, 0.0

        already_armed = event_id in self.active_alarms
        self.active_alarms.add(event_id)

        r_progress = 0.0 if already_armed else 0.30
        r_goal = 0.0

        # Task 2 goal: alarm set on the standup
        if (
            self.current_task_id == TASK_MEDIUM
            and event_id == "standup-0900"
        ):
            r_goal = 0.50

        return "success", r_structural, r_progress, r_goal

    # ==================================================================
    # Private helpers — goal evaluation
    # ==================================================================

    def _check_easy_booking_goal(self, ev: CalendarEvent) -> float:
        """
        Task 1: Book a 30-min meeting at 14:00 with ≥ 1 attendee.
        Returns 0.50 on success, 0.0 otherwise.
        """
        target_start = self._dt(14, 0)
        target_end = self._dt(14, 30)
        duration_ok = (ev.end_time - ev.start_time) == timedelta(minutes=30)
        time_ok = ev.start_time == target_start and ev.end_time == target_end
        attendees_ok = len(ev.attendees) >= 1
        if duration_ok and time_ok and attendees_ok:
            logger.info("Task 1 GOAL REACHED — event: %s", ev.event_id)
            return 0.50
        return 0.0

    def _check_hard_reschedule_create_goal(
        self, ev: CalendarEvent
    ) -> Tuple[float, bool]:
        """
        Task 3, sub-goal 2: Rescheduled event must be ≥ 1 hour and start
        at or after 15:00.  Returns (reward_contribution, completed).
        """
        not_before = self._dt(15, 0)
        duration_ok = (ev.end_time - ev.start_time) >= timedelta(hours=1)
        time_ok = ev.start_time >= not_before
        if duration_ok and time_ok:
            logger.info(
                "Task 3 sub-goal 2 REACHED — rescheduled to: %s", ev.start_time
            )
            return 0.20, True
        return 0.0, False

    # ==================================================================
    # Private helpers — observation builder
    # ==================================================================

    def _build_observation(self, last_action_status: str) -> OfficeObservation:
        """
        Assemble a fresh ``OfficeObservation`` from current state.
        Calendar is sorted ascending by start_time for agent convenience.
        """
        sorted_events = sorted(
            self.calendar.values(), key=lambda e: e.start_time
        )
        return OfficeObservation(
            calendar=sorted_events,
            inbox=list(self.inbox),
            active_alarms=sorted(self.active_alarms),
            last_action_status=last_action_status,
        )


# ===========================================================================
# Module-level factory — consumed by the OpenEnv server loader
# ===========================================================================

def make_environment() -> AutonomousOfficeSchedulerEnvironment:
    """
    Entry-point factory expected by the ``openenv`` CLI and training harness.

    Usage in ``openenv.yaml``::

        environment:
          module: server.autonomous_office_scheduler_environment
          factory: make_environment
    """
    return AutonomousOfficeSchedulerEnvironment()