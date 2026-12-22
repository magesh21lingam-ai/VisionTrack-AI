"""Pure, deterministic Person-to-Weapon association and temporal track smoothing engine."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.utils.image_ops import (
    box_intersection_area_xyxy,
    box_to_box_distance_xyxy,
    extract_xyxy,
    point_to_box_distance_xyxy,
)

AssociationStatus = Literal["linked", "ambiguous", "unassigned"]
AssociationMethod = Literal[
    "hand_proximity",
    "spatial_overlap",
    "torso_proximity",
    "temporal_hold",
    "none",
]

_PALM_LANDMARK_INDICES: tuple[int, ...] = (0, 5, 9, 13, 17)
_HAND_DISTANCE_NORM_MAX = 0.45
_HAND_OUTSIDE_PERSON_NORM_MAX = 0.25
_CONTAINMENT_MIN = 0.20
_TORSO_DISTANCE_NORM_MAX = 0.35
_AMBIGUITY_SCORE_MARGIN = 0.08


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _xyxy_list(box: tuple[float, float, float, float]) -> list[float]:
    return [round(box[0], 2), round(box[1], 2), round(box[2], 2), round(box[3], 2)]


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _landmark_xy(
    lm: Any,
    *,
    frame_w: int | None,
    frame_h: int | None,
) -> tuple[float, float] | None:
    if isinstance(lm, (tuple, list)) and len(lm) >= 2:
        return float(lm[0]), float(lm[1])

    px_x = _get_field(lm, "px_x", None)
    px_y = _get_field(lm, "px_y", None)
    raw_x = _get_field(lm, "x", None)
    raw_y = _get_field(lm, "y", None)

    if frame_w is not None and frame_h is not None and raw_x is not None and raw_y is not None:
        fx, fy = float(raw_x), float(raw_y)
        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
            return fx * float(frame_w), fy * float(frame_h)

    if px_x is not None and px_y is not None:
        return float(px_x), float(px_y)

    if raw_x is not None and raw_y is not None:
        return float(raw_x), float(raw_y)

    return None


@dataclass(frozen=True)
class HandAnchor:
    """Extracted palm center and pixel bbox for one MediaPipe hand."""

    palm_center: tuple[float, float]
    bbox: tuple[float, float, float, float] | None


def extract_hand_anchor(
    hand: Any,
    *,
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> HandAnchor | None:
    """Compute palm center (wrist `0` + MCP `5,9,13,17`) and optional bbox for a hand object."""
    raw_bbox = _get_field(hand, "bbox", None)
    hand_bbox = extract_xyxy(raw_bbox) if raw_bbox is not None else None

    raw_palm = _get_field(hand, "palm_center", None)
    palm_center: tuple[float, float] | None = None
    if raw_palm is not None:
        if isinstance(raw_palm, Mapping):
            palm_center = (float(raw_palm["x"]), float(raw_palm["y"]))
        elif isinstance(raw_palm, (tuple, list)) and len(raw_palm) >= 2:
            palm_center = (float(raw_palm[0]), float(raw_palm[1]))

    landmarks = _get_field(hand, "landmarks", None)
    all_pts: list[tuple[float, float]] = []
    if landmarks:
        for lm in landmarks:
            pt = _landmark_xy(lm, frame_w=frame_w, frame_h=frame_h)
            if pt is not None:
                all_pts.append(pt)

        if palm_center is None and len(all_pts) >= 18:
            palm_pts = [all_pts[idx] for idx in _PALM_LANDMARK_INDICES]
            palm_center = (
                sum(pt[0] for pt in palm_pts) / len(palm_pts),
                sum(pt[1] for pt in palm_pts) / len(palm_pts),
            )

        if hand_bbox is None and all_pts:
            xs = [pt[0] for pt in all_pts]
            ys = [pt[1] for pt in all_pts]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            pad_x = max(4.0, (max_x - min_x) * 0.12)
            pad_y = max(4.0, (max_y - min_y) * 0.12)
            bx1 = max(0.0, min_x - pad_x)
            by1 = max(0.0, min_y - pad_y)
            bx2 = max(bx1 + 1.0, max_x + pad_x)
            by2 = max(by1 + 1.0, max_y + pad_y)
            if frame_w is not None:
                bx2 = min(float(frame_w), bx2)
            if frame_h is not None:
                by2 = min(float(frame_h), by2)
            hand_bbox = (bx1, by1, bx2, by2)

    if palm_center is None and hand_bbox is not None:
        palm_center = (
            (hand_bbox[0] + hand_bbox[2]) * 0.5,
            (hand_bbox[1] + hand_bbox[3]) * 0.5,
        )

    if palm_center is None:
        return None
    return HandAnchor(palm_center=palm_center, bbox=hand_bbox)


@dataclass(frozen=True)
class NormalizedPerson:
    """Normalized per-frame person detection/track for pure association scoring."""

    track_id: int
    confidence: float
    bbox: tuple[float, float, float, float]
    area: float
    diag: float
    upper_body_center: tuple[float, float]
    torso_bbox: tuple[float, float, float, float]


def _normalize_person(person: Any) -> NormalizedPerson | None:
    track_id = _get_field(person, "track_id", None)
    raw_bbox = _get_field(person, "bbox", None)
    if track_id is None or raw_bbox is None:
        return None
    bx1, by1, bx2, by2 = extract_xyxy(raw_bbox)
    pw = max(bx2 - bx1, 0.0)
    ph = max(by2 - by1, 0.0)
    area = max(pw * ph, 1.0)
    diag = max(math.hypot(pw, ph), 1.0)
    upper_center = (bx1 + 0.5 * pw, by1 + 0.35 * ph)
    torso_bbox = (bx1, by1, bx2, by1 + 0.70 * ph)
    conf = float(_get_field(person, "confidence", 1.0) or 1.0)
    return NormalizedPerson(
        track_id=int(track_id),
        confidence=conf,
        bbox=(bx1, by1, bx2, by2),
        area=area,
        diag=diag,
        upper_body_center=upper_center,
        torso_bbox=torso_bbox,
    )


def assign_hands_to_persons(
    hands: Sequence[Any],
    persons: Sequence[NormalizedPerson],
    *,
    frame_w: int | None = None,
    frame_h: int | None = None,
) -> dict[int, list[HandAnchor]]:
    """Assign each MediaPipe hand to its owning person via containment + proximity fallback."""
    assigned: dict[int, list[HandAnchor]] = {}
    if not hands or not persons:
        return assigned

    for hand in hands:
        anchor = extract_hand_anchor(hand, frame_w=frame_w, frame_h=frame_h)
        if anchor is None:
            continue
        px, py = anchor.palm_center

        containing: list[tuple[float, float, int]] = []
        for person in persons:
            bx1, by1, bx2, by2 = person.bbox
            if bx1 <= px <= bx2 and by1 <= py <= by2:
                ucx, ucy = person.upper_body_center
                upper_dist = math.hypot(px - ucx, py - ucy)
                containing.append((person.area, upper_dist, person.track_id))

        if containing:
            containing.sort(key=lambda item: (item[0], item[1], item[2]))
            owner_id = containing[0][2]
            assigned.setdefault(owner_id, []).append(anchor)
            continue

        nearest: list[tuple[float, float, int]] = []
        for person in persons:
            dist = point_to_box_distance_xyxy(px, py, person.bbox)
            if dist <= _HAND_OUTSIDE_PERSON_NORM_MAX * person.diag:
                nearest.append((dist / person.diag, person.area, person.track_id))

        if nearest:
            nearest.sort(key=lambda item: (item[0], item[1], item[2]))
            owner_id = nearest[0][2]
            assigned.setdefault(owner_id, []).append(anchor)

    return assigned


@dataclass(frozen=True)
class PairScore:
    """Pairwise `(weapon, person)` compatibility result."""

    person_track_id: int
    person_bbox: tuple[float, float, float, float]
    score: float
    method: AssociationMethod
    hand_anchor: tuple[float, float] | None = None
    hand_score: float = 0.0
    overlap_score: float = 0.0
    torso_score: float = 0.0


def score_weapon_person_pair(
    weapon_bbox: tuple[float, float, float, float],
    person: NormalizedPerson,
    assigned_hands: Sequence[HandAnchor],
) -> PairScore:
    """Score one `(weapon, person)` pair across hand proximity, containment, and upper-torso fallback."""
    ww = max(weapon_bbox[2] - weapon_bbox[0], 0.0)
    wh = max(weapon_bbox[3] - weapon_bbox[1], 0.0)
    weapon_area = max(ww * wh, 1.0)

    # 1. Hand proximity (highest priority when hands are assigned to this person)
    best_hand_score = 0.0
    best_hand_anchor: tuple[float, float] | None = None
    best_hand_overlap = 0.0
    for anchor in assigned_hands:
        hx, hy = anchor.palm_center
        hand_dist = point_to_box_distance_xyxy(hx, hy, weapon_bbox)
        norm_hand_dist = hand_dist / person.diag
        overlap_ratio = 0.0
        if anchor.bbox is not None:
            inter = box_intersection_area_xyxy(anchor.bbox, weapon_bbox)
            if inter > 0.0:
                hand_area = max(
                    (anchor.bbox[2] - anchor.bbox[0]) * (anchor.bbox[3] - anchor.bbox[1]),
                    1.0,
                )
                overlap_ratio = inter / min(hand_area, weapon_area)

        if norm_hand_dist <= _HAND_DISTANCE_NORM_MAX or overlap_ratio > 0.0:
            raw_hand_score = _clip01(1.0 - norm_hand_dist / _HAND_DISTANCE_NORM_MAX)
            if overlap_ratio > 0.0:
                raw_hand_score = _clip01(max(raw_hand_score, 0.85) + 0.15 * _clip01(overlap_ratio))
            if raw_hand_score > best_hand_score:
                best_hand_score = raw_hand_score
                best_hand_anchor = anchor.palm_center
                best_hand_overlap = overlap_ratio

    # 2. Spatial overlap (weapon-in-person containment; works when MediaPipe is OFF)
    overlap_score = 0.0
    inter_wp = box_intersection_area_xyxy(weapon_bbox, person.bbox)
    containment = inter_wp / weapon_area
    if containment >= _CONTAINMENT_MIN:
        frac = min(1.0, (containment - _CONTAINMENT_MIN) / (1.0 - _CONTAINMENT_MIN))
        overlap_score = 0.35 + frac * (0.90 - 0.35)

    # 3. Upper-torso proximity fallback
    torso_score = 0.0
    torso_dist = box_to_box_distance_xyxy(weapon_bbox, person.torso_bbox)
    norm_torso_dist = torso_dist / person.diag
    if norm_torso_dist <= _TORSO_DISTANCE_NORM_MAX:
        torso_score = _clip01(1.0 - norm_torso_dist / _TORSO_DISTANCE_NORM_MAX) * 0.70

    best_non_hand = max(overlap_score, torso_score)
    if best_hand_score > 0.0 and (
        best_hand_score >= best_non_hand or best_hand_overlap > 0.0
    ):
        chosen_method: AssociationMethod = "hand_proximity"
        chosen_score = max(best_hand_score, best_non_hand) if best_hand_overlap > 0.0 else best_hand_score
    elif overlap_score >= torso_score and overlap_score > 0.0:
        chosen_method = "spatial_overlap"
        chosen_score = overlap_score
    elif torso_score > 0.0:
        chosen_method = "torso_proximity"
        chosen_score = torso_score
    else:
        chosen_method = "none"
        chosen_score = 0.0

    return PairScore(
        person_track_id=person.track_id,
        person_bbox=person.bbox,
        score=round(_clip01(chosen_score), 4),
        method=chosen_method,
        hand_anchor=best_hand_anchor if chosen_method == "hand_proximity" else None,
        hand_score=round(best_hand_score, 4),
        overlap_score=round(overlap_score, 4),
        torso_score=round(torso_score, 4),
    )


@dataclass(frozen=True)
class WeaponAssociationDecision:
    """Association decision produced for a single weapon detection on a single frame."""

    weapon_track_id: int | None
    weapon_class: str
    weapon_bbox: tuple[float, float, float, float]
    associated_person_track_id: int | None
    associated_person_bbox: list[float] | None
    association_status: AssociationStatus
    association_method: AssociationMethod
    association_score: float | None
    candidate_person_track_ids: list[int] = field(default_factory=list)
    hand_anchor: tuple[float, float] | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return schema-compatible association metadata fields for item/report serialization."""
        return {
            "associated_person_track_id": self.associated_person_track_id,
            "associated_person_bbox": (
                list(self.associated_person_bbox) if self.associated_person_bbox is not None else None
            ),
            "association_status": self.association_status,
            "association_method": self.association_method,
            "association_score": self.association_score,
            "candidate_person_track_ids": list(self.candidate_person_track_ids),
        }


@dataclass
class _TrackLinkState:
    window: deque[dict[int, float]]
    active_person_id: int | None = None
    active_person_bbox: list[float] | None = None
    active_method: AssociationMethod = "none"
    active_score: float | None = None
    active_hand_anchor: tuple[float, float] | None = None
    hold_steps_used: int = 0


@dataclass
class _SummaryAccumulator:
    weapon_track_id: int | None
    person_track_id: int | None
    first_frame: int
    last_frame: int
    frames_observed: int = 0
    frames_linked: int = 0
    peak_score: float = 0.0
    class_votes: Counter[str] = field(default_factory=Counter)
    method_votes: Counter[str] = field(default_factory=Counter)
    saw_ambiguous: bool = False

    def record(
        self,
        *,
        frame_index: int,
        weapon_class: str,
        status: AssociationStatus,
        method: AssociationMethod,
        score: float | None,
    ) -> None:
        self.first_frame = min(self.first_frame, frame_index)
        self.last_frame = max(self.last_frame, frame_index)
        self.frames_observed += 1
        if status == "linked":
            self.frames_linked += 1
        elif status == "ambiguous":
            self.saw_ambiguous = True
        if score is not None:
            self.peak_score = max(self.peak_score, float(score))
        self.class_votes[weapon_class] += 1
        self.method_votes[method] += 1

    def to_dict(self) -> dict[str, Any]:
        weapon_class = self.class_votes.most_common(1)[0][0]
        if self.person_track_id is not None:
            status: AssociationStatus = "linked"
        elif self.saw_ambiguous:
            status = "ambiguous"
        else:
            status = "unassigned"

        concrete_methods = {
            m: c for m, c in self.method_votes.items() if m not in {"temporal_hold", "none"}
        }
        if concrete_methods:
            primary_method = max(concrete_methods.items(), key=lambda pair: (pair[1], pair[0]))[0]
        elif self.method_votes:
            primary_method = self.method_votes.most_common(1)[0][0]
        else:
            primary_method = "none"

        return {
            "weapon_track_id": self.weapon_track_id,
            "weapon_class": weapon_class,
            "person_track_id": self.person_track_id,
            "status": status,
            "frames_linked": self.frames_linked,
            "primary_method": primary_method,
            "peak_score": round(self.peak_score, 4),
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
        }


class PersonWeaponAssociator:
    """Deterministic weapon-to-person associator with bounded temporal track smoothing."""

    def __init__(
        self,
        *,
        min_association_score: float = 0.25,
        window_size: int = 6,
        switch_margin: float = 0.15,
        max_hold_steps: int = 2,
    ) -> None:
        self.min_association_score = float(min_association_score)
        self.window_size = max(1, int(window_size))
        self.switch_margin = max(0.0, float(switch_margin))
        self.max_hold_steps = max(0, int(max_hold_steps))
        self._states: dict[int, _TrackLinkState] = {}
        self._history_log: list[tuple[int, WeaponAssociationDecision]] = []

    def _evaluate_frame_pair_scores(
        self,
        weapon_bbox: tuple[float, float, float, float],
        persons: Sequence[NormalizedPerson],
        hands_by_person: Mapping[int, Sequence[HandAnchor]],
    ) -> list[PairScore]:
        scores: list[PairScore] = []
        for person in persons:
            pair = score_weapon_person_pair(
                weapon_bbox,
                person,
                hands_by_person.get(person.track_id, ()),
            )
            scores.append(pair)
        scores.sort(key=lambda item: (-item.score, 0 if item.method == "hand_proximity" else 1, item.person_track_id))
        return scores

    def _raw_decision_from_pairs(
        self,
        *,
        weapon_track_id: int | None,
        weapon_class: str,
        weapon_bbox: tuple[float, float, float, float],
        pair_scores: Sequence[PairScore],
    ) -> WeaponAssociationDecision:
        passing = [p for p in pair_scores if p.score >= self.min_association_score]
        if not passing:
            return WeaponAssociationDecision(
                weapon_track_id=weapon_track_id,
                weapon_class=weapon_class,
                weapon_bbox=weapon_bbox,
                associated_person_track_id=None,
                associated_person_bbox=None,
                association_status="unassigned",
                association_method="none",
                association_score=(pair_scores[0].score if pair_scores and pair_scores[0].score > 0.0 else None),
                candidate_person_track_ids=[],
                hand_anchor=None,
            )

        best = passing[0]
        if len(passing) >= 2:
            second = passing[1]
            clear_hand_win = (
                best.method == "hand_proximity" and second.method != "hand_proximity"
            )
            if not clear_hand_win and abs(best.score - second.score) < _AMBIGUITY_SCORE_MARGIN:
                return WeaponAssociationDecision(
                    weapon_track_id=weapon_track_id,
                    weapon_class=weapon_class,
                    weapon_bbox=weapon_bbox,
                    associated_person_track_id=None,
                    associated_person_bbox=None,
                    association_status="ambiguous",
                    association_method=best.method,
                    association_score=best.score,
                    candidate_person_track_ids=[best.person_track_id, second.person_track_id],
                    hand_anchor=None,
                )

        return WeaponAssociationDecision(
            weapon_track_id=weapon_track_id,
            weapon_class=weapon_class,
            weapon_bbox=weapon_bbox,
            associated_person_track_id=best.person_track_id,
            associated_person_bbox=_xyxy_list(best.person_bbox),
            association_status="linked",
            association_method=best.method,
            association_score=best.score,
            candidate_person_track_ids=[p.person_track_id for p in passing[:3]],
            hand_anchor=best.hand_anchor,
        )

    def _smoothed_decision(
        self,
        *,
        state: _TrackLinkState,
        weapon_track_id: int,
        weapon_class: str,
        weapon_bbox: tuple[float, float, float, float],
        pair_scores: Sequence[PairScore],
        person_map: Mapping[int, NormalizedPerson],
    ) -> WeaponAssociationDecision:
        pair_by_pid = {p.person_track_id: p for p in pair_scores}
        frame_scores = {
            p.person_track_id: p.score for p in pair_scores if p.score > 0.0
        }
        state.window.append(frame_scores)

        raw = self._raw_decision_from_pairs(
            weapon_track_id=weapon_track_id,
            weapon_class=weapon_class,
            weapon_bbox=weapon_bbox,
            pair_scores=pair_scores,
        )

        n_frames = len(state.window)
        smoothed_scores: dict[int, float] = {}
        all_pids: set[int] = set()
        for entry in state.window:
            all_pids.update(entry.keys())
        for pid in all_pids:
            smoothed_scores[pid] = round(
                sum(entry.get(pid, 0.0) for entry in state.window) / float(max(n_frames, 1)),
                4,
            )

        active_id = state.active_person_id
        if active_id is not None:
            active_in_frame = active_id in person_map
            active_pair = pair_by_pid.get(active_id)
            active_smooth = smoothed_scores.get(active_id, 0.0)

            # Check if a challenger has decisively overtaken the active holder
            best_challenger: tuple[int, float, PairScore] | None = None
            for cand_pid, cand_smooth in sorted(
                smoothed_scores.items(), key=lambda pair: (-pair[1], pair[0])
            ):
                if cand_pid == active_id:
                    continue
                cand_pair = pair_by_pid.get(cand_pid)
                if cand_pair is None or cand_pair.score < self.min_association_score:
                    continue
                if (
                    cand_smooth >= self.min_association_score
                    and cand_smooth >= active_smooth + self.switch_margin
                ):
                    best_challenger = (cand_pid, cand_smooth, cand_pair)
                    break

            if best_challenger is not None:
                cand_pid, _cand_smooth, cand_pair = best_challenger
                state.active_person_id = cand_pid
                state.active_person_bbox = _xyxy_list(cand_pair.person_bbox)
                state.active_method = cand_pair.method
                state.active_score = cand_pair.score
                state.active_hand_anchor = cand_pair.hand_anchor
                state.hold_steps_used = 0
                return WeaponAssociationDecision(
                    weapon_track_id=weapon_track_id,
                    weapon_class=weapon_class,
                    weapon_bbox=weapon_bbox,
                    associated_person_track_id=cand_pid,
                    associated_person_bbox=state.active_person_bbox,
                    association_status="linked",
                    association_method=cand_pair.method,
                    association_score=cand_pair.score,
                    candidate_person_track_ids=[p.person_track_id for p in pair_scores if p.score >= self.min_association_score][:3],
                    hand_anchor=cand_pair.hand_anchor,
                )

            # Active holder is visible and passes (either directly or within smoothing window)
            if active_in_frame and active_pair is not None and (
                active_pair.score >= self.min_association_score
                or active_smooth >= self.min_association_score
            ):
                effective_score = max(active_pair.score, active_smooth)
                effective_method = (
                    active_pair.method
                    if active_pair.method != "none"
                    else state.active_method
                )
                state.active_person_bbox = _xyxy_list(active_pair.person_bbox)
                state.active_method = effective_method
                state.active_score = round(effective_score, 4)
                state.active_hand_anchor = active_pair.hand_anchor
                state.hold_steps_used = 0
                return WeaponAssociationDecision(
                    weapon_track_id=weapon_track_id,
                    weapon_class=weapon_class,
                    weapon_bbox=weapon_bbox,
                    associated_person_track_id=active_id,
                    associated_person_bbox=state.active_person_bbox,
                    association_status="linked",
                    association_method=effective_method,
                    association_score=round(effective_score, 4),
                    candidate_person_track_ids=raw.candidate_person_track_ids or [active_id],
                    hand_anchor=active_pair.hand_anchor,
                )

            # Active holder's person box dropped out for <= max_hold_steps -> temporal_hold
            if not active_in_frame and state.hold_steps_used < self.max_hold_steps:
                state.hold_steps_used += 1
                held_score = round(max(self.min_association_score, active_smooth), 4)
                return WeaponAssociationDecision(
                    weapon_track_id=weapon_track_id,
                    weapon_class=weapon_class,
                    weapon_bbox=weapon_bbox,
                    associated_person_track_id=active_id,
                    associated_person_bbox=(
                        list(state.active_person_bbox)
                        if state.active_person_bbox is not None
                        else None
                    ),
                    association_status="linked",
                    association_method="temporal_hold",
                    association_score=held_score,
                    candidate_person_track_ids=[active_id],
                    hand_anchor=None,
                )

            # Active holder lost or timed out -> clear and fall through to raw evaluation
            state.active_person_id = None
            state.active_person_bbox = None
            state.active_method = "none"
            state.active_score = None
            state.active_hand_anchor = None
            state.hold_steps_used = 0

        if raw.association_status == "linked" and raw.associated_person_track_id is not None:
            state.active_person_id = raw.associated_person_track_id
            state.active_person_bbox = (
                list(raw.associated_person_bbox) if raw.associated_person_bbox is not None else None
            )
            state.active_method = raw.association_method
            state.active_score = raw.association_score
            state.active_hand_anchor = raw.hand_anchor
            state.hold_steps_used = 0

        return raw

    def update_frame(
        self,
        *,
        frame_index: int,
        weapons: Sequence[Any],
        persons: Sequence[Any],
        hands: Sequence[Any] | None = None,
        frame_w: int | None = None,
        frame_h: int | None = None,
    ) -> list[WeaponAssociationDecision]:
        """Associate detected weapons on `frame_index` to owning person tracks cleanly."""
        norm_persons = [p for raw in persons if (p := _normalize_person(raw)) is not None]
        person_map = {p.track_id: p for p in norm_persons}
        hands_by_person = assign_hands_to_persons(
            hands or (),
            norm_persons,
            frame_w=frame_w,
            frame_h=frame_h,
        )

        active_weapon_tids: set[int] = set()
        decisions: list[WeaponAssociationDecision] = []

        for weapon in weapons:
            raw_bbox = _get_field(weapon, "bbox", None)
            if raw_bbox is None:
                continue
            w_bbox = extract_xyxy(raw_bbox)
            w_class = str(_get_field(weapon, "class_name", "weapon"))
            raw_tid = _get_field(weapon, "track_id", None)
            weapon_tid = int(raw_tid) if raw_tid is not None else None

            pair_scores = self._evaluate_frame_pair_scores(
                w_bbox, norm_persons, hands_by_person
            )

            if weapon_tid is None:
                decision = self._raw_decision_from_pairs(
                    weapon_track_id=None,
                    weapon_class=w_class,
                    weapon_bbox=w_bbox,
                    pair_scores=pair_scores,
                )
            else:
                active_weapon_tids.add(weapon_tid)
                state = self._states.get(weapon_tid)
                if state is None:
                    state = _TrackLinkState(window=deque(maxlen=self.window_size))
                    self._states[weapon_tid] = state
                decision = self._smoothed_decision(
                    state=state,
                    weapon_track_id=weapon_tid,
                    weapon_class=w_class,
                    weapon_bbox=w_bbox,
                    pair_scores=pair_scores,
                    person_map=person_map,
                )

            decisions.append(decision)
            self._history_log.append((frame_index, decision))

        # Dropping a weapon immediately stops holding (no ghost boxes or stale hold resurrection).
        absent_tids = [tid for tid in self._states if tid not in active_weapon_tids]
        for tid in absent_tids:
            state = self._states[tid]
            state.active_person_id = None
            state.active_person_bbox = None
            state.active_method = "none"
            state.active_score = None
            state.active_hand_anchor = None
            state.hold_steps_used = 0
            state.window.clear()

        return decisions

    def build_summary(self) -> list[dict[str, Any]]:
        """Return deduplicated weapon-to-person link summaries across all processed frames."""
        linked_weapon_keys: set[int | None] = set()
        grouped: dict[tuple[int | None, int | None], _SummaryAccumulator] = {}

        for frame_index, decision in self._history_log:
            if (
                decision.association_status == "linked"
                and decision.associated_person_track_id is not None
            ):
                linked_weapon_keys.add(decision.weapon_track_id)

        for frame_index, decision in self._history_log:
            if (
                decision.associated_person_track_id is None
                and decision.weapon_track_id is not None
                and decision.weapon_track_id in linked_weapon_keys
            ):
                # Do not clutter summary with fallback unassigned row when track has linked entries.
                continue

            key = (decision.weapon_track_id, decision.associated_person_track_id)
            acc = grouped.get(key)
            if acc is None:
                acc = _SummaryAccumulator(
                    weapon_track_id=decision.weapon_track_id,
                    person_track_id=decision.associated_person_track_id,
                    first_frame=frame_index,
                    last_frame=frame_index,
                )
                grouped[key] = acc
            acc.record(
                frame_index=frame_index,
                weapon_class=decision.weapon_class,
                status=decision.association_status,
                method=decision.association_method,
                score=decision.association_score,
            )

        results = [acc.to_dict() for acc in grouped.values()]
        results.sort(
            key=lambda item: (
                item["weapon_track_id"] if item["weapon_track_id"] is not None else 10**9,
                item["first_frame"],
                item["person_track_id"] if item["person_track_id"] is not None else 10**9,
            )
        )
        return results
