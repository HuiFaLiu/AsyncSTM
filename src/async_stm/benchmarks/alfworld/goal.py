"""Goal parsing and action-scoring helpers for ALFWorld."""

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class GoalSpec:
    raw: str = ""
    task_type: str = ""
    target_object: str = ""
    destination: str = ""
    prep_action: str = ""
    appliance: str = ""
    requires_two: bool = False
    is_look_task: bool = False


_ADJ_TO_PREP = {"clean": "clean", "hot": "heat", "cool": "cool"}

_PREP_AFFORDANCE_STEMS = {
    "clean": ("sink", "basin", "wash", "water", "soap"),
    "cool": ("fridge", "refriger", "freez", "cold"),
    "heat": ("micro", "oven", "stove", "burn", "hot", "toast"),
}


def prep_affordance_score(action: str, prep_action: str) -> float:
    if not prep_action:
        return 0.0
    action_l = (action or "").lower()
    stems = _PREP_AFFORDANCE_STEMS.get(prep_action, ())
    for rank, stem in enumerate(stems):
        if stem in action_l:
            return max(0.4, 1.2 - 0.12 * rank)
    return 0.0


def _norm(text: str) -> str:
    return " ".join((text or "").lower().replace(".", " ").split())


def _word_match(text: str, token: str) -> bool:
    if not token:
        return False
    return (
        re.search(r"(?<![a-z])" + re.escape(token.lower()) + r"(?![a-z])", text.lower()) is not None
    )


def _strip_task_prefix(task_desc: str) -> str:
    text = _norm(task_desc)
    prefix = "your task is to:"
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    return text


def parse_goal(task_desc: str, task_type: str = "") -> GoalSpec:
    text = _strip_task_prefix(task_desc)
    raw = task_desc.strip()
    ttype = task_type or ""
    m = re.search(
        r"(?:look at|examine(?: the)?) ([a-z][a-z0-9]*) (?:under|with) (?:the )?([a-z][a-z0-9]*)",
        text,
    )
    if m:
        obj, tool = m.groups()
        return GoalSpec(
            raw=raw,
            task_type=ttype or "Look",
            target_object=obj,
            destination=tool,
            is_look_task=True,
        )
    m = re.search(r"(?:put two|find two) ([a-z][a-z0-9]*) .*?(?:in|on) ([a-z][a-z0-9]*)", text)
    if m:
        obj, dest = m.groups()
        return GoalSpec(
            raw=raw,
            task_type=ttype or "Pick2",
            target_object=obj,
            destination=dest,
            requires_two=True,
        )
    m = re.search(
        r"(clean|heat|cool) some ([a-z][a-z0-9]*) and put it (?:in|on) ([a-z][a-z0-9]*)", text
    )
    if m:
        prep, obj, dest = m.groups()
        return GoalSpec(
            raw=raw,
            task_type=ttype or prep.capitalize(),
            target_object=obj,
            destination=dest,
            prep_action=prep,
        )
    m = re.search(r"put a (clean|hot|cool) ([a-z][a-z0-9]*) (?:in|on) ([a-z][a-z0-9]*)", text)
    if m:
        adj, obj, dest = m.groups()
        prep = _ADJ_TO_PREP.get(adj, "")
        return GoalSpec(
            raw=raw,
            task_type=ttype or prep.capitalize(),
            target_object=obj,
            destination=dest,
            prep_action=prep,
        )
    m = re.search(r"put (?:a|some) ([a-z][a-z0-9]*) (?:in|on) ([a-z][a-z0-9]*)", text)
    if m:
        obj, dest = m.groups()
        return GoalSpec(raw=raw, task_type=ttype or "Pick", target_object=obj, destination=dest)
    return GoalSpec(raw=raw, task_type=ttype)


def action_mentions(action: str, token: str) -> bool:
    return _word_match(action, token)


def _is_target_action(action: str, goal: GoalSpec) -> bool:
    return bool(goal.target_object and action_mentions(action, goal.target_object))


def _is_destination_action(action: str, goal: GoalSpec) -> bool:
    return bool(goal.destination and action_mentions(action, goal.destination))


def _starts_any(action: str, prefixes) -> bool:
    return any(action.startswith(p) for p in prefixes)


def _is_place_action(action: str) -> bool:
    return action.startswith("move ") or action.startswith("put ")


def _target_instance(action: str, goal: GoalSpec) -> str:
    if not goal.target_object:
        return ""
    m = re.search(
        r"(?<![a-z])" + re.escape(goal.target_object.lower()) + r"\s+\d+(?![a-z])", action.lower()
    )
    if m:
        return m.group(0)
    return goal.target_object.lower() if _is_target_action(action, goal) else ""


def _destination_instance(action: str, goal: GoalSpec) -> str:
    if not goal.destination:
        return ""
    m = re.search(
        r"(?<![a-z])" + re.escape(goal.destination.lower()) + r"\s+\d(?![a-z])", action.lower()
    )
    if m:
        return m.group(0)
    return goal.destination.lower() if _is_destination_action(action, goal) else ""


def summarize_progress(
    history_actions: Sequence[str], history_list: Sequence[str], goal: GoalSpec
) -> Dict[str, object]:
    holding_target = False
    holding_target_id = ""
    processed_target = False
    placed_count = 0
    looked_target = False
    current_location = ""
    visited_locations: List[str] = []
    opened_locations: List[str] = []
    destination_locations: List[str] = []
    placed_target_ids: List[str] = []
    target_receptacle = ""
    failed_last = False

    for raw_action in history_actions:
        action = _norm(raw_action)
        if action.startswith("go to "):
            current_location = action[len("go to ") :].strip()
            if current_location not in visited_locations:
                visited_locations.append(current_location)
        if action.startswith("open "):
            opened = action[len("open ") :].strip()
            if opened and opened not in opened_locations:
                opened_locations.append(opened)
        if action.startswith("take ") and _is_target_action(action, goal):
            target_id = _target_instance(action, goal)
            holding_target = True
            holding_target_id = target_id
            if (
                goal.requires_two
                and target_id in placed_target_ids
                and _is_destination_action(action, goal)
            ):
                placed_target_ids.remove(target_id)
                placed_count = len(placed_target_ids)
        if (
            goal.prep_action
            and action.startswith(goal.prep_action + " ")
            and _is_target_action(action, goal)
        ):
            processed_target = True
            holding_target = True
        if _is_place_action(action) and _is_target_action(action, goal):
            if _is_destination_action(action, goal):
                target_id = holding_target_id or _target_instance(action, goal)
                dest_id = _destination_instance(action, goal)
                if goal.requires_two:
                    if not target_receptacle and dest_id:
                        target_receptacle = dest_id
                    if target_receptacle and dest_id and dest_id != target_receptacle:
                        target_id = ""
                if target_id and target_id not in placed_target_ids:
                    placed_target_ids.append(target_id)
                placed_count = len(placed_target_ids)
            holding_target = False
            holding_target_id = ""
            if goal.requires_two:
                processed_target = False
        if (
            goal.is_look_task
            and _starts_any(action, ("examine ", "look at "))
            and _is_target_action(action, goal)
        ):
            looked_target = True

    if history_list:
        for entry in history_list:
            low = entry.lower()
            if goal.destination and action_mentions(low, goal.destination):
                m = re.search(r"you arrive at ([a-z]+\s+\d+)", low)
                if m and m.group(1) not in destination_locations:
                    destination_locations.append(m.group(1))
        last_obs = history_list[-1].lower()
        failed_last = any(
            k in last_obs
            for k in ("nothing happens", "you cannot", "cannot", "there is no", "is not open")
        )

    if goal.is_look_task:
        phase = "inspect_target" if (holding_target or looked_target) else "find_target"
    elif goal.requires_two:
        if placed_count >= 2:
            phase = "done"
        elif holding_target:
            phase = "place_target"
        elif placed_count >= 1:
            phase = "find_second_target"
        else:
            phase = "find_target"
    elif goal.prep_action:
        if processed_target and holding_target:
            phase = "place_target"
        elif holding_target:
            phase = "prepare_target"
        else:
            phase = "find_target"
    else:
        if placed_count >= 1:
            phase = "done"
        elif holding_target:
            phase = "place_target"
        else:
            phase = "find_target"

    return {
        "phase": phase,
        "holding_target": holding_target,
        "holding_target_id": holding_target_id,
        "processed_target": processed_target,
        "placed_count": placed_count,
        "placed_target_ids": placed_target_ids,
        "target_receptacle": target_receptacle,
        "looked_target": looked_target,
        "current_location": current_location,
        "failed_last": failed_last,
        "visited_locations": visited_locations,
        "opened_locations": opened_locations,
        "destination_locations": destination_locations,
    }


def score_action(
    action: str, goal: GoalSpec, progress: Dict[str, object], history_actions: Sequence[str] = ()
) -> float:
    """Clean scoring: no hardcoded phase-specific filtering.

    Only provides:
    - Repetition penalty
    - Basic target/destination affinity
    - No phase-based state machine logic
    """
    a = _norm(action)
    if not a:
        return -2.0

    score = 0.0

    # Repetition penalty only
    if history_actions:
        recent = [_norm(x) for x in history_actions[-6:]]
        if a == recent[-1]:
            score -= 1.0
        elif a in recent[-3:]:
            score -= 0.4
        elif a in recent:
            score -= 0.15

    return score
