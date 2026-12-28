"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Activity title & description editing with 3-way remote sync reconciliation.

Rules:
- Local edits in RunningManager are persisted to `activities` and protected so
  subsequent resyncs NEVER overwrite them silently.
- When a remote provider (e.g. Garmin Connect) modifies the title or description
  compared to the last synced baseline, a pending proposal is recorded so the
  user can accept the remote version or keep their local version in 1 click.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo, BaseRepo

METADATA_STATE_FILE = "activity_metadata_state.csv"
METADATA_STATE_HEADERS: List[str] = [
    "activityId",
    "localNameEdited",
    "localDescriptionEdited",
    "lastRemoteName",
    "lastRemoteDescription",
    "pendingRemoteName",
    "pendingRemoteDescription",
    "pendingSource",
]


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    return "" if text.lower() == "nan" else text.strip()


def _clean_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


@dataclass(frozen=True)
class PendingMetadataProposal:
    """Remote title/description change waiting for explicit user confirmation."""

    activity_id: str
    source: str
    current_name: str
    current_description: str
    proposed_name: Optional[str]
    proposed_description: Optional[str]


class ActivityMetadataStateRepo(BaseRepo):
    """Persistence table for local-edit flags, remote baselines, and pending proposals."""

    def __init__(self, storage: CsvStorage) -> None:
        super().__init__(
            storage,
            METADATA_STATE_FILE,
            METADATA_STATE_HEADERS,
            id_column="activityId",
        )


class ActivityMetadataService:
    """Manage local title/description edits and remote change proposals."""

    def __init__(self, storage: CsvStorage) -> None:
        self.storage = storage
        self.activities = ActivitiesRepo(storage)
        self.state_repo = ActivityMetadataStateRepo(storage)

    def load_state_map(self) -> Dict[str, Dict[str, Any]]:
        """Load all persisted metadata state rows once into an O(1) dict keyed by activityId."""
        df = self.state_repo.list()
        if df.empty or "activityId" not in df.columns:
            return {}
        return {str(r["activityId"]): dict(r) for _, r in df.iterrows() if str(r.get("activityId") or "")}

    def save_state_updates(self, updates: Mapping[str, Mapping[str, Any]]) -> None:
        """Persist a batch of activity_metadata_state upserts in one single table write."""
        if not updates:
            return
        df = self.state_repo.list()
        rows_by_id: Dict[str, Dict[str, Any]] = {}
        if not df.empty and "activityId" in df.columns:
            for _, r in df.iterrows():
                aid = str(r.get("activityId") or "")
                if aid:
                    rows_by_id[aid] = {h: r.get(h, "") for h in self.state_repo.headers}
        for aid, payload in updates.items():
            key = str(aid)
            merged = dict(rows_by_id.get(key, {h: "" for h in self.state_repo.headers}))
            merged["activityId"] = key
            for h in self.state_repo.headers:
                if h in payload:
                    merged[h] = payload[h]
            rows_by_id[key] = merged
        out_df = pd.DataFrame(list(rows_by_id.values()), columns=self.state_repo.headers)
        self.storage.write_csv(self.state_repo.file_name, out_df)

    @staticmethod
    def compute_remote_reconciliation(
        *,
        remote_name: str,
        remote_description: str = "",
        source: str = "garmin",
        current_row: Mapping[str, Any],
        existing_state: Optional[Mapping[str, Any]],
        raw_detail: Optional[Mapping[str, Any]] = None,
    ) -> tuple[bool, Optional[Dict[str, Any]]]:
        """Pure in-memory reconciliation returning `(proposal_created, new_state_row_or_None)`.

        Returns `(False, None)` immediately when the existing state already matches
        the remote values so unchanged activities trigger zero DB writes.
        """
        r_name = _clean_str(remote_name)
        r_desc = _clean_str(remote_description)
        cur_name = _clean_str(current_row.get("name"))
        cur_desc = _clean_str(current_row.get("description")) or _clean_str(
            (raw_detail or {}).get("description") or (raw_detail or {}).get("private_note")
        )

        if existing_state is None:
            base_name = _clean_str((raw_detail or {}).get("name")) or cur_name
            base_desc = _clean_str(
                (raw_detail or {}).get("description") or (raw_detail or {}).get("private_note")
            ) or cur_desc
            local_name_edited = bool(cur_name and base_name and cur_name != base_name)
            local_desc_edited = bool(cur_desc and base_desc and cur_desc != base_desc)
            existing_pending_name = ""
            existing_pending_desc = ""
        else:
            base_name = _clean_str(existing_state.get("lastRemoteName"))
            base_desc = _clean_str(existing_state.get("lastRemoteDescription"))
            local_name_edited = _clean_bool(existing_state.get("localNameEdited"))
            local_desc_edited = _clean_bool(existing_state.get("localDescriptionEdited"))
            existing_pending_name = _clean_str(existing_state.get("pendingRemoteName"))
            existing_pending_desc = _clean_str(existing_state.get("pendingRemoteDescription"))

        name_changed_remotely = bool(r_name) and (r_name != base_name) and (r_name != cur_name)
        desc_changed_remotely = bool(r_desc) and (r_desc != base_desc) and (r_desc != cur_desc)

        pending_name = (
            r_name
            if name_changed_remotely
            else (existing_pending_name if existing_pending_name != cur_name else "")
        )
        pending_desc = (
            r_desc
            if desc_changed_remotely
            else (existing_pending_desc if existing_pending_desc != cur_desc else "")
        )

        has_proposal = bool(pending_name or pending_desc)
        next_source = source if has_proposal else ""
        if existing_state is not None:
            if (
                pending_name == existing_pending_name
                and pending_desc == existing_pending_desc
                and next_source == _clean_str(existing_state.get("pendingSource"))
            ):
                return False, None

        return (
            name_changed_remotely or desc_changed_remotely,
            {
                "localNameEdited": local_name_edited,
                "localDescriptionEdited": local_desc_edited,
                "lastRemoteName": base_name,
                "lastRemoteDescription": base_desc,
                "pendingRemoteName": pending_name,
                "pendingRemoteDescription": pending_desc,
                "pendingSource": next_source,
            },
        )

    def record_remote_baseline(
        self,
        activity_id: str,
        *,
        remote_name: str,
        remote_description: str = "",
        source: str = "garmin",
    ) -> None:
        """Store initial remote title/description baseline on fresh activity import."""
        aid = str(activity_id)
        if self.state_repo.get(aid) is not None:
            return
        self.state_repo.update(
            aid,
            {
                "localNameEdited": False,
                "localDescriptionEdited": False,
                "lastRemoteName": _clean_str(remote_name),
                "lastRemoteDescription": _clean_str(remote_description),
                "pendingRemoteName": "",
                "pendingRemoteDescription": "",
                "pendingSource": source,
            },
        )

    def save_local_edit(
        self,
        activity_id: str,
        *,
        title: str,
        description: str,
        raw_detail: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Persist user title/description edits and protect them against resync overwrites."""
        aid = str(activity_id)
        existing_act = self.activities.get(aid)
        if existing_act is None:
            raise ValueError(f"Activité `{aid}` introuvable.")

        new_title = _clean_str(title)
        new_desc = _clean_str(description)
        if not new_title:
            raise ValueError("Le titre de l'activité ne peut pas être vide.")

        prev_name = _clean_str(existing_act.get("name")) or _clean_str((raw_detail or {}).get("name"))
        prev_desc = _clean_str(existing_act.get("description")) or _clean_str(
            (raw_detail or {}).get("description") or (raw_detail or {}).get("private_note")
        )

        st_row = self.state_repo.get(aid) or {}
        base_remote_name = (
            _clean_str(st_row.get("lastRemoteName"))
            if st_row
            else (_clean_str((raw_detail or {}).get("name")) or prev_name)
        )
        base_remote_desc = (
            _clean_str(st_row.get("lastRemoteDescription"))
            if st_row
            else (
                _clean_str((raw_detail or {}).get("description") or (raw_detail or {}).get("private_note"))
                or prev_desc
            )
        )

        local_name_edited = _clean_bool(st_row.get("localNameEdited")) or (new_title != base_remote_name)
        local_desc_edited = _clean_bool(st_row.get("localDescriptionEdited")) or (new_desc != base_remote_desc)

        self.activities.update(aid, {"name": new_title, "description": new_desc})
        self.state_repo.update(
            aid,
            {
                "localNameEdited": local_name_edited,
                "localDescriptionEdited": local_desc_edited,
                "lastRemoteName": base_remote_name,
                "lastRemoteDescription": base_remote_desc,
                "pendingRemoteName": "",
                "pendingRemoteDescription": "",
                "pendingSource": _clean_str(st_row.get("pendingSource")),
            },
        )

    def reconcile_remote_metadata(
        self,
        activity_id: str,
        *,
        remote_name: str,
        remote_description: str = "",
        source: str = "garmin",
        current_row: Optional[Mapping[str, Any]] = None,
        raw_detail: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Compare incoming remote metadata against stored baseline.

        - Never overwrites local title/description silently.
        - If remote changed compared to lastRemote* and differs from current local value,
          records a pending proposal and returns True.
        """
        aid = str(activity_id)
        act = dict(current_row) if current_row is not None else (self.activities.get(aid) or {})
        if not act:
            return False

        r_name = _clean_str(remote_name)
        r_desc = _clean_str(remote_description)
        cur_name = _clean_str(act.get("name"))
        cur_desc = _clean_str(act.get("description")) or _clean_str(
            (raw_detail or {}).get("description") or (raw_detail or {}).get("private_note")
        )

        st_row = self.state_repo.get(aid)
        if st_row is None:
            base_name = _clean_str((raw_detail or {}).get("name")) or cur_name
            base_desc = _clean_str(
                (raw_detail or {}).get("description") or (raw_detail or {}).get("private_note")
            ) or cur_desc
            local_name_edited = bool(cur_name and base_name and cur_name != base_name)
            local_desc_edited = bool(cur_desc and base_desc and cur_desc != base_desc)
            existing_pending_name = ""
            existing_pending_desc = ""
        else:
            base_name = _clean_str(st_row.get("lastRemoteName"))
            base_desc = _clean_str(st_row.get("lastRemoteDescription"))
            local_name_edited = _clean_bool(st_row.get("localNameEdited"))
            local_desc_edited = _clean_bool(st_row.get("localDescriptionEdited"))
            existing_pending_name = _clean_str(st_row.get("pendingRemoteName"))
            existing_pending_desc = _clean_str(st_row.get("pendingRemoteDescription"))

        name_changed_remotely = bool(r_name) and (r_name != base_name) and (r_name != cur_name)
        desc_changed_remotely = bool(r_desc) and (r_desc != base_desc) and (r_desc != cur_desc)

        pending_name = (
            r_name
            if name_changed_remotely
            else (existing_pending_name if existing_pending_name != cur_name else "")
        )
        pending_desc = (
            r_desc
            if desc_changed_remotely
            else (existing_pending_desc if existing_pending_desc != cur_desc else "")
        )

        has_proposal = bool(pending_name or pending_desc)
        self.state_repo.update(
            aid,
            {
                "localNameEdited": local_name_edited,
                "localDescriptionEdited": local_desc_edited,
                "lastRemoteName": base_name,
                "lastRemoteDescription": base_desc,
                "pendingRemoteName": pending_name,
                "pendingRemoteDescription": pending_desc,
                "pendingSource": source if has_proposal else "",
            },
        )
        return name_changed_remotely or desc_changed_remotely

    def get_pending_proposal(self, activity_id: str) -> Optional[PendingMetadataProposal]:
        aid = str(activity_id)
        st_row = self.state_repo.get(aid)
        if not st_row:
            return None
        p_name = _clean_str(st_row.get("pendingRemoteName"))
        p_desc = _clean_str(st_row.get("pendingRemoteDescription"))
        if not p_name and not p_desc:
            return None
        act = self.activities.get(aid) or {}
        cur_name = _clean_str(act.get("name"))
        cur_desc = _clean_str(act.get("description"))
        prop_name = p_name if (p_name and p_name != cur_name) else None
        prop_desc = p_desc if (p_desc and p_desc != cur_desc) else None
        if prop_name is None and prop_desc is None:
            return None
        return PendingMetadataProposal(
            activity_id=aid,
            source=_clean_str(st_row.get("pendingSource")) or "garmin",
            current_name=cur_name,
            current_description=cur_desc,
            proposed_name=prop_name,
            proposed_description=prop_desc,
        )

    def list_pending_proposals(self, athlete_id: Optional[str] = None) -> List[PendingMetadataProposal]:
        df = self.state_repo.list()
        if df.empty:
            return []
        allowed_ids: Optional[set[str]] = None
        if athlete_id:
            acts = self.activities.list(athleteId=athlete_id)
            allowed_ids = set(acts["activityId"].astype(str)) if not acts.empty else set()
        proposals: List[PendingMetadataProposal] = []
        for row in df.to_dict(orient="records"):
            aid = _clean_str(row.get("activityId"))
            if not aid or (allowed_ids is not None and aid not in allowed_ids):
                continue
            prop = self.get_pending_proposal(aid)
            if prop is not None:
                proposals.append(prop)
        return proposals

    def accept_proposal(self, activity_id: str) -> bool:
        """Apply pending remote title/description to the local activity and advance baseline."""
        aid = str(activity_id)
        prop = self.get_pending_proposal(aid)
        st_row = self.state_repo.get(aid)
        if prop is None or st_row is None:
            return False

        updates: Dict[str, Any] = {}
        new_base_name = _clean_str(st_row.get("lastRemoteName"))
        new_base_desc = _clean_str(st_row.get("lastRemoteDescription"))
        local_name_edited = _clean_bool(st_row.get("localNameEdited"))
        local_desc_edited = _clean_bool(st_row.get("localDescriptionEdited"))

        if prop.proposed_name is not None:
            updates["name"] = prop.proposed_name
            new_base_name = prop.proposed_name
            local_name_edited = False
        if prop.proposed_description is not None:
            updates["description"] = prop.proposed_description
            new_base_desc = prop.proposed_description
            local_desc_edited = False

        if updates:
            self.activities.update(aid, updates)
        self.state_repo.update(
            aid,
            {
                "localNameEdited": local_name_edited,
                "localDescriptionEdited": local_desc_edited,
                "lastRemoteName": new_base_name,
                "lastRemoteDescription": new_base_desc,
                "pendingRemoteName": "",
                "pendingRemoteDescription": "",
                "pendingSource": "",
            },
        )
        return True

    def dismiss_proposal(self, activity_id: str) -> bool:
        """Keep local title/description and mark remote change as acknowledged."""
        aid = str(activity_id)
        prop = self.get_pending_proposal(aid)
        st_row = self.state_repo.get(aid)
        if prop is None or st_row is None:
            return False

        new_base_name = prop.proposed_name or _clean_str(st_row.get("lastRemoteName"))
        new_base_desc = prop.proposed_description or _clean_str(st_row.get("lastRemoteDescription"))
        self.state_repo.update(
            aid,
            {
                "localNameEdited": True if prop.proposed_name else _clean_bool(st_row.get("localNameEdited")),
                "localDescriptionEdited": (
                    True if prop.proposed_description else _clean_bool(st_row.get("localDescriptionEdited"))
                ),
                "lastRemoteName": new_base_name,
                "lastRemoteDescription": new_base_desc,
                "pendingRemoteName": "",
                "pendingRemoteDescription": "",
                "pendingSource": "",
            },
        )
        return True
