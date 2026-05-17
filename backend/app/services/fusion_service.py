"""
Fusion Service
Combines face and gait recognition results using weighted, decision-level,
and adaptive fusion strategies.
"""

import logging
from typing import List, Dict, Any, Optional
from uuid import UUID

logger = logging.getLogger(__name__)


class FusionService:
    """Combine face and gait recognition scores into a unified identity decision."""

    def __init__(self, face_weight: float = 0.6, gait_weight: float = 0.4):
        if abs(face_weight + gait_weight - 1.0) > 1e-6:
            raise ValueError("face_weight + gait_weight must equal 1.0")
        self.face_weight = face_weight
        self.gait_weight = gait_weight

    # ------------------------------------------------------------------
    # Core fusion methods
    # ------------------------------------------------------------------

    def weighted_fusion(
        self, face_result: Dict[str, Any], gait_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Weighted score fusion.

        Combines face and gait confidence scores using fixed weights.
        The matched person must be the same from both modalities (or at least
        one modality must identify a person).
        """
        face_conf = face_result.get("face_confidence", 0.0)
        gait_conf = gait_result.get("gait_confidence", 0.0)

        # Determine the winning person
        person_id, person_name, employee_id = self._reconcile_identity(face_result, gait_result)

        fusion_score = self.face_weight * face_conf + self.gait_weight * gait_conf

        return {
            "person_id": person_id,
            "person_name": person_name,
            "employee_id": employee_id,
            "face_confidence": face_conf,
            "gait_confidence": gait_conf,
            "fusion_score": round(fusion_score, 4),
            "is_identified": person_id is not None and fusion_score >= 0.5,
            "fusion_method": "weighted",
            "face_bbox": face_result.get("bbox"),
            "gait_bbox": gait_result.get("bbox"),
        }

    def decision_fusion(
        self,
        face_result: Dict[str, Any],
        gait_result: Dict[str, Any],
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Decision-level (majority vote) fusion.

        Each modality casts an independent binary vote; the final decision is
        based on agreement or the higher-confidence modality when they disagree.
        """
        face_conf = face_result.get("face_confidence", 0.0)
        gait_conf = gait_result.get("gait_confidence", 0.0)
        face_vote = face_conf >= threshold
        gait_vote = gait_conf >= threshold

        if face_vote and gait_vote:
            # Both agree → use weighted average
            fusion_score = self.face_weight * face_conf + self.gait_weight * gait_conf
        elif face_vote or gait_vote:
            # Disagree → defer to the more confident modality
            fusion_score = max(face_conf, gait_conf) * 0.8  # penalty for disagreement
        else:
            fusion_score = self.face_weight * face_conf + self.gait_weight * gait_conf

        person_id, person_name, employee_id = self._reconcile_identity(face_result, gait_result)
        is_identified = person_id is not None and fusion_score >= threshold

        return {
            "person_id": person_id,
            "person_name": person_name,
            "employee_id": employee_id,
            "face_confidence": face_conf,
            "gait_confidence": gait_conf,
            "fusion_score": round(fusion_score, 4),
            "is_identified": is_identified,
            "fusion_method": "decision",
            "face_vote": face_vote,
            "gait_vote": gait_vote,
            "face_bbox": face_result.get("bbox"),
            "gait_bbox": gait_result.get("bbox"),
        }

    def adaptive_fusion(
        self,
        face_result: Dict[str, Any],
        gait_result: Dict[str, Any],
        occlusion_level: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Adaptive fusion that increases gait weight when the face is occluded.

        Parameters
        ----------
        face_result     : dict from face recognition
        gait_result     : dict from gait recognition
        occlusion_level : float in [0, 1] – 0 = fully visible, 1 = fully occluded
        """
        occlusion_level = max(0.0, min(1.0, occlusion_level))

        # Adjust weights based on occlusion
        adjusted_face_weight = self.face_weight * (1.0 - occlusion_level)
        adjusted_gait_weight = self.gait_weight + self.face_weight * occlusion_level

        # Normalise so they still sum to 1
        total = adjusted_face_weight + adjusted_gait_weight
        if total > 0:
            adjusted_face_weight /= total
            adjusted_gait_weight /= total

        face_conf = face_result.get("face_confidence", 0.0)
        gait_conf = gait_result.get("gait_confidence", 0.0)

        fusion_score = adjusted_face_weight * face_conf + adjusted_gait_weight * gait_conf
        person_id, person_name, employee_id = self._reconcile_identity(face_result, gait_result)

        return {
            "person_id": person_id,
            "person_name": person_name,
            "employee_id": employee_id,
            "face_confidence": face_conf,
            "gait_confidence": gait_conf,
            "fusion_score": round(fusion_score, 4),
            "is_identified": person_id is not None and fusion_score >= 0.5,
            "fusion_method": "adaptive",
            "occlusion_level": occlusion_level,
            "applied_face_weight": round(adjusted_face_weight, 4),
            "applied_gait_weight": round(adjusted_gait_weight, 4),
            "face_bbox": face_result.get("bbox"),
            "gait_bbox": gait_result.get("bbox"),
        }

    def fuse_results(
        self,
        face_results: List[Dict[str, Any]],
        gait_results: List[Dict[str, Any]],
        method: str = "weighted",
        occlusion_level: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Fuse lists of face and gait results.

        Matches results by person_id when possible; if one list is empty,
        the non-empty list is returned with zero confidence for the missing modality.

        Parameters
        ----------
        face_results    : list of face recognition results
        gait_results    : list of gait recognition results
        method          : 'weighted' | 'decision' | 'adaptive'
        occlusion_level : float for adaptive fusion

        Returns
        -------
        list of FusionResult-like dicts
        """
        fused: List[Dict[str, Any]] = []

        if not face_results and not gait_results:
            return fused

        # Build lookup dicts by person_id
        face_by_id: Dict[Optional[str], Dict[str, Any]] = {}
        gait_by_id: Dict[Optional[str], Dict[str, Any]] = {}

        for fr in face_results:
            pid = str(fr.get("person_id")) if fr.get("person_id") else None
            face_by_id[pid] = fr

        for gr in gait_results:
            pid = str(gr.get("person_id")) if gr.get("person_id") else None
            gait_by_id[pid] = gr

        # Collect all unique keys
        all_keys = set(face_by_id.keys()) | set(gait_by_id.keys())

        # Empty result templates
        empty_face = {"face_confidence": 0.0, "person_id": None, "person_name": "Unknown", "employee_id": None}
        empty_gait = {"gait_confidence": 0.0, "person_id": None, "person_name": "Unknown", "employee_id": None}

        for key in all_keys:
            fr = face_by_id.get(key, empty_face)
            gr = gait_by_id.get(key, empty_gait)

            try:
                if method == "decision":
                    result = self.decision_fusion(fr, gr)
                elif method == "adaptive":
                    result = self.adaptive_fusion(fr, gr, occlusion_level)
                else:
                    result = self.weighted_fusion(fr, gr)
                fused.append(result)
            except Exception as e:
                logger.error(f"Fusion error for key={key}: {e}")

        return fused

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reconcile_identity(
        self,
        face_result: Dict[str, Any],
        gait_result: Dict[str, Any],
    ):
        """
        Determine the final person identity from face and gait results.

        Rules (in order of priority):
          1. Both agree on the same non-None person_id → use that identity.
          2. Only one modality has a non-None result → use that.
          3. They disagree → use the one with higher confidence.
        """
        face_id = face_result.get("person_id")
        gait_id = gait_result.get("person_id")
        face_conf = face_result.get("face_confidence", 0.0)
        gait_conf = gait_result.get("gait_confidence", 0.0)

        if face_id is not None and face_id == gait_id:
            return (
                face_id,
                face_result.get("person_name", "Unknown"),
                face_result.get("employee_id"),
            )

        if face_id is not None and gait_id is None:
            return (
                face_id,
                face_result.get("person_name", "Unknown"),
                face_result.get("employee_id"),
            )

        if gait_id is not None and face_id is None:
            return (
                gait_id,
                gait_result.get("person_name", "Unknown"),
                gait_result.get("employee_id"),
            )

        # Both non-None but disagree → higher confidence wins
        if face_conf >= gait_conf:
            return (
                face_id,
                face_result.get("person_name", "Unknown"),
                face_result.get("employee_id"),
            )
        return (
            gait_id,
            gait_result.get("person_name", "Unknown"),
            gait_result.get("employee_id"),
        )
