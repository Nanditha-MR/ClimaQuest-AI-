"""
ClimaQuest AI — Vision Module: Spatiotemporal Multi-Object Storm Tracker
Kalman-assisted Hungarian bipartite matching for deformable convective cells,
computing velocity vectors, bearing, growth rates, and topological cell splitting & merging.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from .features import StormCellFeatures
from .detector import DetectedStormCell


class StormTrack:
    """Maintains the continuous spatiotemporal trajectory and lifecycle of a storm."""

    def __init__(
        self,
        track_id: int,
        initial_cell: DetectedStormCell,
        initial_features: StormCellFeatures,
        timestamp: str,
        parent_ids: Optional[List[int]] = None,
        lineage_event: str = "GENESIS",
    ):
        self.track_id = track_id
        self.history_features: List[StormCellFeatures] = [initial_features]
        self.history_timestamps: List[str] = [timestamp]
        self.history_centroids: List[Tuple[float, float]] = [initial_features.centroid_px]
        self.latest_mask: np.ndarray = initial_cell.mask
        self.latest_contour: np.ndarray = initial_cell.contour
        self.missed_frames: int = 0
        self.age_frames: int = 1
        self.status: str = lineage_event if lineage_event in ["SPLIT", "MERGED"] else "GENESIS"

        # Topological Lineage Graph
        self.parent_ids: List[int] = parent_ids or []
        self.child_ids: List[int] = []
        self.lineage_event: str = lineage_event  # GENESIS, SPLIT, MERGED, CONTINUING

        # Kalman Filter state: [x, y, vx, vy]
        cx, cy = initial_features.centroid_px
        self.state = np.array([cx, cy, 0.0, 0.0], dtype=np.float32)
        # Covariance matrix
        self.P = np.eye(4, dtype=np.float32) * 50.0

        # Motion & Trend metrics
        self.velocity_kmh = (0.0, 0.0)
        self.speed_kmh: float = 0.0
        self.bearing_deg: float = 0.0  # Meteorological bearing: 0 = North, 90 = East
        self.growth_rate_pct_hr: float = 0.0
        self.intensity_trend_dbz_hr: float = 0.0

        # Shape deformation & persistence metrics
        self.solidity_rate_per_hr: float = 0.0
        self.eccentricity_rate_per_hr: float = 0.0
        self.circularity_rate_per_hr: float = 0.0
        self.orientation_rate_deg_hr: float = 0.0
        self.shape_persistence_iou: float = 1.0
        self.persistence_score: float = 0.1

        # Atmospheric Motion Vector (AMV) / Optical flow metrics
        self.optical_flow_metrics: Dict[str, float] = {}

    def predict_position(self, dt: float = 1.0) -> Tuple[float, float]:
        """Predicts centroid position using constant velocity model."""
        pred_x = self.state[0] + self.state[2] * dt
        pred_y = self.state[1] + self.state[3] * dt
        return float(pred_x), float(pred_y)

    def update(
        self,
        cell: DetectedStormCell,
        features: StormCellFeatures,
        timestamp: str,
        dt_hours: float = 0.25,
        resolution_km: float = 2.5,
    ):
        """Updates track with newly matched observation."""
        prev_mask = self.latest_mask
        self.history_features.append(features)
        self.history_timestamps.append(timestamp)
        self.history_centroids.append(features.centroid_px)
        self.latest_mask = cell.mask
        self.latest_contour = cell.contour
        self.missed_frames = 0
        self.age_frames += 1

        # Kalman update: Measurement z = [cx, cy]
        cx, cy = features.centroid_px
        z = np.array([cx, cy], dtype=np.float32)

        # Measurement matrix H
        H = np.zeros((2, 4), dtype=np.float32)
        H[0, 0] = 1.0
        H[1, 1] = 1.0

        # Measurement noise R & Process noise Q
        R = np.eye(2, dtype=np.float32) * 4.0
        Q = np.eye(4, dtype=np.float32) * 2.0

        # Prediction step
        F = np.eye(4, dtype=np.float32)
        F[0, 2] = 1.0
        F[1, 3] = 1.0
        x_pred = F @ self.state
        P_pred = F @ self.P @ F.T + Q

        # Kalman Gain
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        # Update state and covariance
        y_residual = z - (H @ x_pred)
        self.state = x_pred + K @ y_residual
        self.P = (np.eye(4, dtype=np.float32) - K @ H) @ P_pred

        # Kinematic calculations
        vx_px = self.state[2]
        vy_px = self.state[3]
        vx_kmh = (vx_px * resolution_km) / max(0.001, dt_hours)
        # Note: image y points southwards (down), so -vy corresponds to northward movement
        vy_kmh = (-vy_px * resolution_km) / max(0.001, dt_hours)
        self.velocity_kmh = (float(vx_kmh), float(vy_kmh))
        self.speed_kmh = float(np.sqrt(vx_kmh**2 + vy_kmh**2))

        # Meteorological bearing angle: 0 deg = North, 90 deg = East
        bearing = np.degrees(np.arctan2(vx_kmh, vy_kmh))
        self.bearing_deg = float(bearing % 360.0)

        # Growth Rate (% area change per hour)
        prev_area = self.history_features[-2].area_km2
        curr_area = features.area_km2
        if prev_area > 0 and dt_hours > 0:
            self.growth_rate_pct_hr = float(((curr_area - prev_area) / prev_area) / dt_hours * 100.0)
        else:
            self.growth_rate_pct_hr = 0.0

        # Intensity Trend (dBZ or mm/h change per hour)
        prev_feat = self.history_features[-2]
        prev_max_i = prev_feat.max_intensity
        curr_max_i = features.max_intensity
        self.intensity_trend_dbz_hr = float((curr_max_i - prev_max_i) / max(0.001, dt_hours))

        # Shape deformation rates
        inv_dt = 1.0 / max(0.001, dt_hours)
        self.solidity_rate_per_hr = float((features.solidity - prev_feat.solidity) * inv_dt)
        self.eccentricity_rate_per_hr = float((features.eccentricity - prev_feat.eccentricity) * inv_dt)
        self.circularity_rate_per_hr = float((features.circularity - prev_feat.circularity) * inv_dt)

        # Shortest angular difference in [0, 180) ellipse orientation
        d_orient = (features.orientation_deg - prev_feat.orientation_deg + 90.0) % 180.0 - 90.0
        self.orientation_rate_deg_hr = float(d_orient * inv_dt)

        # Frame-to-frame mask overlap (shape persistence IoU)
        intersection = np.logical_and(prev_mask > 0, cell.mask > 0).sum()
        union = np.logical_or(prev_mask > 0, cell.mask > 0).sum()
        self.shape_persistence_iou = float(intersection / union) if union > 0 else 0.0

        # Composite Persistence Score [0.0, 1.0]: combines longevity, core retention, & spatial stability
        age_factor = min(1.0, self.age_frames / 10.0)
        core_factor = min(1.0, features.core_ratio * 3.0)
        self.persistence_score = float(
            min(1.0, max(0.0, 0.45 * age_factor + 0.30 * self.shape_persistence_iou + 0.25 * core_factor))
        )

        # Lifecycle Status Classification
        if self.growth_rate_pct_hr > 25.0 and self.intensity_trend_dbz_hr >= 0:
            self.status = "INTENSIFYING"
        elif features.core_ratio > 0.15 and abs(self.growth_rate_pct_hr) <= 25.0:
            self.status = "MATURE"
        elif self.growth_rate_pct_hr < -20.0 or features.core_ratio < 0.03:
            self.status = "DISSIPATING"
        else:
            self.status = "ACTIVE"


class StormTracker:
    """
    Tracks multiple convective storms across time sequences using Kalman-predicted
    spatial distance, morphological IoU, and topological splitting / merging analysis.
    """

    def __init__(
        self,
        max_search_radius_px: float = 60.0,
        max_missed_frames: int = 2,
        dt_hours: float = 0.25,
        resolution_km: float = 2.5,
        split_overlap_threshold: float = 0.15,
        merge_overlap_threshold: float = 0.15,
    ):
        self.max_search_radius_px = max_search_radius_px
        self.max_missed_frames = max_missed_frames
        self.dt_hours = dt_hours
        self.resolution_km = resolution_km
        self.split_overlap_threshold = split_overlap_threshold
        self.merge_overlap_threshold = merge_overlap_threshold
        self.active_tracks: List[StormTrack] = []
        self.terminated_tracks: List[StormTrack] = []
        self.next_track_id: int = 1

    def update_frame(
        self,
        candidates: List[DetectedStormCell],
        features_list: List[StormCellFeatures],
        timestamp: str,
    ) -> List[StormTrack]:
        """
        Updates tracks with candidates from a new frame.
        """
        if len(self.active_tracks) == 0:
            # Initialize tracks for all candidates in first frame
            for cell, feat in zip(candidates, features_list):
                track = StormTrack(
                    track_id=self.next_track_id,
                    initial_cell=cell,
                    initial_features=feat,
                    timestamp=timestamp,
                    lineage_event="GENESIS",
                )
                self.active_tracks.append(track)
                self.next_track_id += 1
            return self.active_tracks

        num_tracks = len(self.active_tracks)
        num_candidates = len(candidates)

        if num_candidates == 0:
            for track in self.active_tracks:
                track.missed_frames += 1
            self._prune_dead_tracks()
            return [t for t in self.active_tracks if t.missed_frames == 0]

        # Build Cost Matrix (Tracks x Candidates) and Overlap Matrix
        cost_matrix = np.full((num_tracks, num_candidates), fill_value=1e5, dtype=np.float32)
        overlap_matrix = np.zeros((num_tracks, num_candidates), dtype=np.float32)

        for t_idx, track in enumerate(self.active_tracks):
            pred_x, pred_y = track.predict_position(dt=1.0)
            track_last_feat = track.history_features[-1]

            for c_idx, cand_feat in enumerate(features_list):
                cand_cx, cand_cy = cand_feat.centroid_px
                dist = np.sqrt((pred_x - cand_cx) ** 2 + (pred_y - cand_cy) ** 2)

                cand_cell = candidates[c_idx]
                intersection = np.logical_and(track.latest_mask, cand_cell.mask).sum()
                union = np.logical_or(track.latest_mask, cand_cell.mask).sum()
                iou = float(intersection / union) if union > 0 else 0.0

                # Fraction of candidate area covered by previous track mask
                cand_overlap = float(intersection / (cand_cell.mask.sum() / 255.0)) if cand_cell.mask.sum() > 0 else 0.0
                overlap_matrix[t_idx, c_idx] = cand_overlap

                if dist <= self.max_search_radius_px:
                    dist_cost = dist / self.max_search_radius_px
                    iou_cost = 1.0 - iou
                    delta_int = abs(track_last_feat.max_intensity - cand_feat.max_intensity) / 75.0
                    area_ratio = min(track_last_feat.area_px, cand_feat.area_px) / max(
                        track_last_feat.area_px, cand_feat.area_px
                    )
                    area_cost = 1.0 - area_ratio

                    composite_cost = (
                        0.45 * dist_cost
                        + 0.25 * iou_cost
                        + 0.15 * delta_int
                        + 0.15 * area_cost
                    )
                    cost_matrix[t_idx, c_idx] = composite_cost

        # Global optimal matching using Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_tracks = set()
        matched_candidates = set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 0.85:  # Maximum allowable cost threshold
                self.active_tracks[r].update(
                    cell=candidates[c],
                    features=features_list[c],
                    timestamp=timestamp,
                    dt_hours=self.dt_hours,
                    resolution_km=self.resolution_km,
                )
                matched_tracks.add(r)
                matched_candidates.add(c)

        # Topological Splitting Analysis:
        # Check unmatched candidates that split from an already-matched parent track
        for c_idx in range(num_candidates):
            if c_idx not in matched_candidates:
                parent_t_idx = None
                best_overlap = 0.0

                for t_idx in matched_tracks:
                    ov = overlap_matrix[t_idx, c_idx]
                    if ov > self.split_overlap_threshold and ov > best_overlap:
                        best_overlap = ov
                        parent_t_idx = t_idx

                if parent_t_idx is not None:
                    parent_track = self.active_tracks[parent_t_idx]
                    daughter_track = StormTrack(
                        track_id=self.next_track_id,
                        initial_cell=candidates[c_idx],
                        initial_features=features_list[c_idx],
                        timestamp=timestamp,
                        parent_ids=[parent_track.track_id],
                        lineage_event="SPLIT",
                    )
                    parent_track.child_ids.append(daughter_track.track_id)
                    parent_track.status = "SPLIT_PARENT"
                    self.active_tracks.append(daughter_track)
                    self.next_track_id += 1
                    matched_candidates.add(c_idx)

        # Topological Merging Analysis:
        # Check unmatched tracks whose masks substantially overlap with a matched candidate
        for t_idx in range(num_tracks):
            if t_idx not in matched_tracks:
                for matched_c_idx in matched_candidates:
                    if overlap_matrix[t_idx, matched_c_idx] > self.merge_overlap_threshold:
                        # Find which track was matched to this candidate
                        surviving_track = None
                        for r, c in zip(row_ind, col_ind):
                            if c == matched_c_idx:
                                surviving_track = self.active_tracks[r]
                                break

                        if surviving_track and surviving_track.track_id != self.active_tracks[t_idx].track_id:
                            merging_track = self.active_tracks[t_idx]
                            merging_track.status = "MERGED"
                            merging_track.child_ids.append(surviving_track.track_id)
                            surviving_track.parent_ids.append(merging_track.track_id)
                            surviving_track.lineage_event = "MERGED"
                            matched_tracks.add(t_idx)
                            break

        # Remaining unmatched tracks count as missed
        for t_idx in range(num_tracks):
            if t_idx not in matched_tracks:
                self.active_tracks[t_idx].missed_frames += 1

        # Remaining unmatched candidates become new tracks (Genesis)
        for c_idx in range(num_candidates):
            if c_idx not in matched_candidates:
                new_track = StormTrack(
                    track_id=self.next_track_id,
                    initial_cell=candidates[c_idx],
                    initial_features=features_list[c_idx],
                    timestamp=timestamp,
                    lineage_event="GENESIS",
                )
                self.active_tracks.append(new_track)
                self.next_track_id += 1

        self._prune_dead_tracks()
        return [t for t in self.active_tracks if t.missed_frames == 0]

    def _prune_dead_tracks(self):
        """Marks tracks exceeding missed threshold or merged as TERMINATED and retires them."""
        surviving = []
        for track in self.active_tracks:
            if track.missed_frames > self.max_missed_frames or track.status == "MERGED":
                if track.status != "MERGED":
                    track.status = "TERMINATED"
                self.terminated_tracks.append(track)
            else:
                surviving.append(track)
        self.active_tracks = surviving
