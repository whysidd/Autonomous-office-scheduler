# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
models.py — autonomous_office_scheduler
========================================
Production-grade Pydantic v2 models for the Meta PyTorch OpenEnv Hackathon.

Environment Goal:
    Train agents to autonomously manage calendars, alarms, and staff
    communication inside a simulated office infrastructure.

Hackathon Task Coverage:
    Task 1 — Easy Booking        : CREATE_EVENT, LIST_EVENTS, SET_ALARM
    Task 2 — Alarm Management    : SET_ALARM, CANCEL_EVENT, LIST_EVENTS
    Task 3 — Complex Rescheduling: UPDATE_EVENT, CANCEL_EVENT, SEND_MESSAGE

OpenEnv Compatibility:
    All three primary base classes (Action, Observation, Reward) are
    imported from openenv_core.env_server and extended here.
    Run `openenv validate models.py` to confirm schema compliance.

Dependencies:
    pip install openenv-core pydantic>=2.0
"""

from __future__ import annotations

import re 
from datetime import datetime
from enum import Enum
from typing import Annotated, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# OpenEnv base classes
# ---------------------------------------------------------------------------
from openenv_core.env_server import Action, Observation, Reward  # type: ignore[import]


# ===========================================================================
# Section 1 — Core Data Structures
# ===========================================================================


class CalendarEvent(BaseModel):
    """
    Represents a single calendar event in the office scheduling system.

    This model is the canonical unit of state for the scheduler.  It is used
    both inside ``OfficeObservation.calendar`` (read) and as the payload of
    ``OfficeAction.new_event_data`` (write).
    """

    event_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_\-]+$",
        description=(
            "Globally unique, URL-safe identifier for this event. "
            "Use a deterministic slug such as 'standup-2025-07-14-0900' "
            "so the agent can reference the same event across turns."
        ),
        examples=["standup-2025-07-14-0900", "q3-review-board-meeting"],
    )
    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Human-readable title displayed on the calendar.",
        examples=["Weekly Engineering Stand-up", "Q3 Budget Review"],
    )
    start_time: datetime = Field(
        ...,
        description=(
            "ISO-8601 datetime (timezone-aware recommended). "
            "Must be strictly before ``end_time``."
        ),
    )
    end_time: datetime = Field(
        ...,
        description=(
            "ISO-8601 datetime (timezone-aware recommended). "
            "Must be strictly after ``start_time``."
        ),
    )
    attendees: List[str] = Field(
        default_factory=list,
        min_length=0,
        description=(
            "Ordered list of attendee identifiers (email addresses or "
            "employee IDs). At least one attendee is recommended; the "
            "reward function applies a small penalty for empty attendee lists."
        ),
        examples=[["alice@corp.com", "bob@corp.com"]],
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def end_must_follow_start(self) -> "CalendarEvent":
        """Guarantee temporal consistency of the event window."""
        if self.end_time <= self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) must be strictly after "
                f"start_time ({self.start_time})."
            )
        return self

    @field_validator("attendees", mode="before")
    @classmethod
    def strip_and_deduplicate_attendees(cls, v: List[str]) -> List[str]:
        """Normalise whitespace and remove duplicates while preserving order."""
        seen: set[str] = set()
        result: List[str] = []
        for item in v:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result

    model_config = {
        "json_schema_extra": {
            "example": {
                "event_id": "standup-2025-07-14-0900",
                "title": "Weekly Engineering Stand-up",
                "start_time": "2025-07-14T09:00:00+00:00",
                "end_time": "2025-07-14T09:30:00+00:00",
                "attendees": ["alice@corp.com", "bob@corp.com"],
            }
        }
    }


# ---------------------------------------------------------------------------


class Notification(BaseModel):
    """
    Represents a message dispatched to a single staff member.

    Used as ``OfficeAction.message_payload`` when the agent issues a
    ``SEND_MESSAGE`` command.  Urgent notifications trigger a higher-priority
    delivery channel in the simulation backend.
    """

    recipient: str = Field(
        ...,
        min_length=1,
        max_length=254,
        description=(
            "Identifier of the message recipient — typically an email "
            "address or an employee ID string."
        ),
        examples=["carol@corp.com", "emp-00042"],
    )
    message_body: str = Field(
        ...,
        min_length=1,
        max_length=2_000,
        description=(
            "Plain-text body of the notification. Keep concise; the "
            "simulation truncates messages beyond 2 000 characters."
        ),
    )
    is_urgent: bool = Field(
        default=False,
        description=(
            "When True the simulation routes the message through the "
            "high-priority channel (e.g., SMS / push notification). "
            "Overuse of urgent messages incurs a reward penalty."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "recipient": "carol@corp.com",
                "message_body": "Your 10:00 stand-up has been rescheduled to 11:00.",
                "is_urgent": False,
            }
        }
    }


# ===========================================================================
# Section 2 — Observation Model
# ===========================================================================


class OfficeObservation(Observation):
    """
    Full state snapshot delivered to the agent at the start of every step.

    The agent must derive its next ``OfficeAction`` exclusively from the
    information present in this object — it has no other channel to query
    the environment.

    Fields
    ------
    calendar:
        All currently scheduled (non-cancelled) events visible to the agent,
        ordered by ``start_time`` ascending.
    inbox:
        Free-text requests arriving from staff (e.g. "Please book a room for
        the design review on Friday at 3 pm").  Each string is one pending
        request.  The agent is rewarded for clearing the inbox.
    active_alarms:
        ``event_id`` values for events that have an active alarm set.
        Cross-reference with ``calendar`` to get full event details.
    last_action_status:
        Human-readable outcome of the *previous* step's action, provided by
        the simulation engine.  Common values:

        * ``"success"``  — the action completed without errors.
        * ``"conflict"`` — a scheduling conflict prevented CREATE/UPDATE.
        * ``"not_found"``— the referenced event_id does not exist.
        * ``"invalid"``  — the action payload failed server-side validation.
        * ``"no_op"``    — the step started (no previous action exists yet).
    """

    calendar: List[CalendarEvent] = Field(
        default_factory=list,
        description=(
            "Ordered (ascending start_time) list of all active calendar "
            "events currently visible to the agent."
        ),
    )
    inbox: List[str] = Field(
        default_factory=list,
        description=(
            "Queue of unprocessed natural-language scheduling requests "
            "submitted by office staff. Index 0 is the oldest request."
        ),
    )
    active_alarms: List[str] = Field(
        default_factory=list,
        description=(
            "Subset of event_ids (from ``calendar``) for which an alarm "
            "is currently armed."
        ),
    )
    last_action_status: str = Field(
        default="no_op",
        description=(
            "Short status string describing the outcome of the agent's "
            "most recent action. Use this for self-correction: if the "
            "value is not 'success', diagnose what went wrong and retry "
            "with a corrected action."
        ),
        examples=["success", "conflict", "not_found", "invalid", "no_op"],
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("active_alarms", mode="after")
    @classmethod
    def alarm_ids_must_be_valid_format(cls, v: List[str]) -> List[str]:
        """Ensure alarm IDs follow the same slug format as CalendarEvent.event_id."""
        pattern = re.compile(r"^[a-zA-Z0-9_\-]+$")
        for alarm_id in v:
            if not pattern.match(alarm_id):
                raise ValueError(
                    f"active_alarm id '{alarm_id}' contains illegal characters. "
                    "Only alphanumerics, hyphens, and underscores are permitted."
                )
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "calendar": [
                    {
                        "event_id": "standup-2025-07-14-0900",
                        "title": "Weekly Engineering Stand-up",
                        "start_time": "2025-07-14T09:00:00+00:00",
                        "end_time": "2025-07-14T09:30:00+00:00",
                        "attendees": ["alice@corp.com", "bob@corp.com"],
                    }
                ],
                "inbox": ["Please reschedule Friday's board meeting to Monday."],
                "active_alarms": ["standup-2025-07-14-0900"],
                "last_action_status": "success",
            }
        }
    }


# ===========================================================================
# Section 3 — Action Model
# ===========================================================================


class CommandType(str, Enum):
    """
    Enumeration of all commands the agent may issue to the office scheduler.

    Design rationale
    ----------------
    Using a closed enum (rather than free-text) prevents the agent from
    hallucinating unsupported operations and makes reward shaping
    straightforward — each command maps to a distinct reward sub-function
    in the environment backend.

    Hackathon task mapping
    ----------------------
    Task 1 — Easy Booking       : LIST_EVENTS → CREATE_EVENT → SET_ALARM
    Task 2 — Alarm Management   : LIST_EVENTS → SET_ALARM / CANCEL_EVENT
    Task 3 — Complex Reschedule : LIST_EVENTS → UPDATE_EVENT → CANCEL_EVENT
                                  → SEND_MESSAGE
    """

    LIST_EVENTS = "LIST_EVENTS"
    """
    Query the current calendar.  No parameters required.
    The simulation responds by populating ``OfficeObservation.calendar``
    on the next step.  Use this as the *first action* whenever the inbox
    contains an ambiguous request that requires context (e.g., checking for
    conflicts before creating an event).
    """

    CREATE_EVENT = "CREATE_EVENT"
    """
    Schedule a new calendar event.
    Required parameter: ``new_event_data`` (a fully populated CalendarEvent).
    The simulation returns ``last_action_status = 'conflict'`` if the
    proposed time window overlaps with an existing event for any attendee.
    Use ``LIST_EVENTS`` first to pre-check availability.
    """

    UPDATE_EVENT = "UPDATE_EVENT"
    """
    Modify an existing calendar event in-place (partial update).
    Required parameters: ``event_id`` (identifies the target event) **and**
    ``new_event_data`` (contains only the fields to be changed — unchanged
    fields should mirror their current values to avoid accidental overwrites).
    Primary action for Task 3 (complex rescheduling).
    """

    CANCEL_EVENT = "CANCEL_EVENT"
    """
    Permanently remove an event from the calendar.
    Required parameter: ``event_id``.
    The simulation automatically disarms any alarms associated with the
    cancelled event.  After cancellation, consider issuing ``SEND_MESSAGE``
    to notify affected attendees (required for full reward in Task 3).
    """

    SEND_MESSAGE = "SEND_MESSAGE"
    """
    Dispatch a notification to a staff member.
    Required parameter: ``message_payload`` (a fully populated Notification).
    Use ``is_urgent=True`` sparingly — the reward function penalises
    over-use of the urgent channel (more than 3 urgent messages per episode).
    Essential for Task 3 to inform attendees of rescheduled or cancelled
    events.
    """

    SET_ALARM = "SET_ALARM"
    """
    Arm a reminder alarm for an existing calendar event.
    Required parameter: ``event_id`` (must already exist in the calendar).
    The simulation will add the event_id to ``OfficeObservation.active_alarms``
    on the next observation.  Core action for Task 2 (alarm management).
    Setting an alarm for a non-existent event returns ``last_action_status
    = 'not_found'``.
    """


# ---------------------------------------------------------------------------

# Reusable annotation for event_id references
_EventIdField = Annotated[
    Optional[str],
    Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_\-]+$",
        description=(
            "The ``event_id`` of the target CalendarEvent. "
            "Required for UPDATE_EVENT, CANCEL_EVENT, and SET_ALARM. "
            "Ignored for LIST_EVENTS, CREATE_EVENT, and SEND_MESSAGE."
        ),
    ),
]


class OfficeAction(Action):
    """
    A single instruction from the agent to the office scheduling environment.

    Every step the agent selects one ``CommandType`` and populates whichever
    optional parameter fields are required by that command.  The environment
    validates the combination and returns ``last_action_status`` in the next
    ``OfficeObservation``.

    Required-parameter matrix
    -------------------------
    +-----------------+----------+----------------+-----------------+
    | command         | event_id | new_event_data | message_payload |
    +=================+==========+================+=================+
    | LIST_EVENTS     | —        | —              | —               |
    | CREATE_EVENT    | —        | ✓ required     | —               |
    | UPDATE_EVENT    | ✓ req.   | ✓ required     | —               |
    | CANCEL_EVENT    | ✓ req.   | —              | —               |
    | SEND_MESSAGE    | —        | —              | ✓ required      |
    | SET_ALARM       | ✓ req.   | —              | —               |
    +-----------------+----------+----------------+-----------------+
    """

    command: CommandType = Field(
        ...,
        description=(
            "The operation to execute this step. "
            "Choose the most targeted command for the current inbox request; "
            "unnecessary LIST_EVENTS calls incur a small time-step penalty."
        ),
    )
    event_id: _EventIdField = None

    new_event_data: Optional[CalendarEvent] = Field(
        default=None,
        description=(
            "Full or partial CalendarEvent to create or update. "
            "Supply for CREATE_EVENT (full) and UPDATE_EVENT (full, "
            "merging desired changes with existing values). "
            "Must be None for LIST_EVENTS, CANCEL_EVENT, SEND_MESSAGE, "
            "and SET_ALARM."
        ),
    )
    message_payload: Optional[Notification] = Field(
        default=None,
        description=(
            "Notification to dispatch. Required for SEND_MESSAGE; "
            "must be None for all other commands. "
            "Prefer ``is_urgent=False`` unless the situation genuinely "
            "warrants interrupting the recipient immediately."
        ),
    )

    # ------------------------------------------------------------------
    # Cross-field validation
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def validate_command_parameter_contract(self) -> "OfficeAction":
        """
        Enforce the required-parameter matrix documented in the class docstring.

        This guard runs before the action reaches the simulation backend,
        providing fast feedback to the agent on structurally invalid actions.
        """
        cmd = self.command

        # Commands that require event_id
        needs_event_id = {
            CommandType.UPDATE_EVENT,
            CommandType.CANCEL_EVENT,
            CommandType.SET_ALARM,
        }
        # Commands that require new_event_data
        needs_event_data = {
            CommandType.CREATE_EVENT,
            CommandType.UPDATE_EVENT,
        }
        # Commands that require message_payload
        needs_message = {CommandType.SEND_MESSAGE}

        errors: list[str] = []

        if cmd in needs_event_id and self.event_id is None:
            errors.append(
                f"``event_id`` is required for command '{cmd.value}'."
            )
        if cmd in needs_event_data and self.new_event_data is None:
            errors.append(
                f"``new_event_data`` is required for command '{cmd.value}'."
            )
        if cmd in needs_message and self.message_payload is None:
            errors.append(
                f"``message_payload`` is required for command '{cmd.value}'."
            )

        # Warn on unnecessary fields (not hard errors — backend will ignore)
        if cmd not in needs_event_id and self.event_id is not None:
            errors.append(
                f"``event_id`` should be None for command '{cmd.value}'. "
                "Supplying it has no effect and may confuse reward attribution."
            )
        if cmd not in needs_event_data and self.new_event_data is not None:
            errors.append(
                f"``new_event_data`` should be None for command '{cmd.value}'."
            )
        if cmd not in needs_message and self.message_payload is not None:
            errors.append(
                f"``message_payload`` should be None for command '{cmd.value}'."
            )

        if errors:
            raise ValueError(" | ".join(errors))

        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                # Task 1 — Easy Booking
                {
                    "command": "CREATE_EVENT",
                    "event_id": None,
                    "new_event_data": {
                        "event_id": "design-review-2025-07-18-1500",
                        "title": "Design Review",
                        "start_time": "2025-07-18T15:00:00+00:00",
                        "end_time": "2025-07-18T16:00:00+00:00",
                        "attendees": ["alice@corp.com", "carol@corp.com"],
                    },
                    "message_payload": None,
                },
                # Task 2 — Alarm Management
                {
                    "command": "SET_ALARM",
                    "event_id": "design-review-2025-07-18-1500",
                    "new_event_data": None,
                    "message_payload": None,
                },
                # Task 3 — Complex Rescheduling
                {
                    "command": "SEND_MESSAGE",
                    "event_id": None,
                    "new_event_data": None,
                    "message_payload": {
                        "recipient": "carol@corp.com",
                        "message_body": (
                            "The board meeting originally scheduled for "
                            "Friday has been moved to Monday at 10:00 AM."
                        ),
                        "is_urgent": False,
                    },
                },
            ]
        }
    }


# ===========================================================================
# Section 4 — Reward Model
# ===========================================================================


class StepReward(Reward):
    """
    Scalar reward signal emitted by the environment at the end of every step.

    Value semantics
    ---------------
    The reward is normalised to [0.0, 1.0] so that agents trained with
    different hyperparameters remain comparable on the leaderboard.

    +----------+-----------------------------------------------------------------+
    | Range    | Typical meaning                                                 |
    +==========+=================================================================+
    | 0.0      | Catastrophic failure (e.g., deleted wrong event, spam-alerted). |
    | 0.0–0.3  | Structural error corrected but task not yet progressed.         |
    | 0.3–0.6  | Partial progress (e.g., event created, alarm not yet set).      |
    | 0.6–0.9  | Task mostly complete; minor sub-optimal choices made.           |
    | 1.0      | Task fully complete, no unnecessary steps taken.                |
    +----------+-----------------------------------------------------------------+

    Reward shaping notes (for curriculum designers)
    ------------------------------------------------
    * A small step-cost of −0.01 is applied internally per step to encourage
      efficiency (fewer steps → higher cumulative reward).
    * ``is_success`` may be used by the trainer for sparse-reward baselines
      without modifying the dense ``value``.
    * ``breakdown`` is optional structured metadata for reward debugging —
      it is not used by the base trainer but is logged to WandB when present.
    """

    value: Annotated[
        float,
        Field(
            ...,
            ge=0.0,
            le=1.0,
            description=(
                "Dense reward scalar in [0.0, 1.0]. "
                "Higher is better. "
                "Cumulative episode reward = sum of per-step values."
            ),
        ),
    ]
    is_success: bool = Field(
        default=False,
        description=(
            "True when the current step fully completed the active "
            "sub-task (e.g., the booking was confirmed, the alarm armed, "
            "or the rescheduling cascade finished). Used for sparse-reward "
            "curriculum and success-rate metrics."
        ),
    )
    breakdown: Optional[dict[str, float]] = Field(
        default=None,
        description=(
            "Optional per-component reward breakdown for debugging and "
            "reward-shaping analysis. Keys are component names "
            "(e.g., 'task_completion', 'step_cost', 'urgency_penalty'); "
            "values are the additive contribution to ``value``."
        ),
        examples=[
            {"task_completion": 0.80, "step_cost": -0.01, "urgency_penalty": 0.00}
        ],
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("value", mode="before")
    @classmethod
    def clamp_reward(cls, v: float) -> float:
        """
        Silently clamp out-of-range values rather than raising, so that
        numerical imprecision in the backend never crashes the training loop.
        """
        return max(0.0, min(1.0, float(v)))

    @model_validator(mode="after")
    def breakdown_must_sum_to_value(self) -> "StepReward":
        """
        When a breakdown is provided, verify it approximately sums to value.
        Tolerance of 1e-4 accounts for floating-point rounding.
        """
        if self.breakdown is not None:
            total = sum(self.breakdown.values())
            if abs(total - self.value) > 1e-4:
                raise ValueError(
                    f"breakdown values sum to {total:.6f} but "
                    f"``value`` is {self.value:.6f}. "
                    "Ensure they are consistent."
                )
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "value": 0.79,
                "is_success": False,
                "breakdown": {
                    "task_completion": 0.80,
                    "step_cost": -0.01,
                    "urgency_penalty": 0.00,
                },
            }
        }
    }


# ===========================================================================
# Section 5 — OpenEnv Schema Registry  (openenv validate entry-point)
# ===========================================================================

#: Mapping consumed by `openenv validate models.py`.
#: The CLI expects a module-level dict named ``OPENENV_SCHEMA`` whose values
#: are Pydantic v2 model classes deriving from the correct base types.
OPENENV_SCHEMA: dict[str, type[BaseModel]] = {
    "observation": OfficeObservation,
    "action": OfficeAction,
    "reward": StepReward,
    # Auxiliary models exposed for the CLI's --full-schema flag
    "calendar_event": CalendarEvent,
    "notification": Notification,
}

__all__ = [
    # Core data structures
    "CalendarEvent",
    "Notification",
    # RL triad
    "OfficeObservation",
    "OfficeAction",
    "StepReward",
    # Enum
    "CommandType",
    # Registry
    "OPENENV_SCHEMA",
]
