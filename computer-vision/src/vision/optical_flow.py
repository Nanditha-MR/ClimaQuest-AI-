"""
ClimaQuest AI — Vision Module: Optical Flow & Atmospheric Motion Vectors (AMVs)
Computes dense fluid velocity fields, cloud advection vectors, horizontal divergence,
relative vorticity (circulation), and convective deformation across consecutive frames.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import cv2


class AtmosphericMotionField:
    """
    Encapsulates optical flow velocity fields (u, v) and physical fluid derivatives.
    """

    def __init__(
        self,
        u_px: np.ndarray,
        v_px: np.ndarray,
        dt_hours: float = 0.25,
        resolution_km: float = 2.5,
    ):
        self.u_px = u_px  # x-velocity in pixels/frame
        self.v_px = v_px  # y-velocity in pixels/frame
        self.dt_hours = dt_hours
        self.resolution_km = resolution_km

        # Convert to physical velocity: km/h
        # Note: image y points south (downwards), so meteorological north velocity is -v
        self.u_kmh = (u_px * resolution_km) / max(0.001, dt_hours)
        self.v_kmh = (-v_px * resolution_km) / max(0.001, dt_hours)
        self.speed_kmh = np.sqrt(self.u_kmh**2 + self.v_kmh**2)

        # Spatial derivatives using central differences (Sobel kernel)
        du_dx = cv2.Sobel(self.u_kmh, cv2.CV_32F, 1, 0, ksize=3) / (2.0 * resolution_km)
        du_dy = -cv2.Sobel(self.u_kmh, cv2.CV_32F, 0, 1, ksize=3) / (2.0 * resolution_km)
        dv_dx = cv2.Sobel(self.v_kmh, cv2.CV_32F, 1, 0, ksize=3) / (2.0 * resolution_km)
        dv_dy = -cv2.Sobel(self.v_kmh, cv2.CV_32F, 0, 1, ksize=3) / (2.0 * resolution_km)

        # Relative Vorticity: curl(V) = dv/dx - du/dy (1/h)
        # Positive = Cyclonic (counter-clockwise in Northern Hemisphere)
        # Negative = Anticyclonic (clockwise)
        self.vorticity = dv_dx - du_dy

        # Horizontal Divergence: div(V) = du/dx + dv/dy (1/h)
        # Positive = Divergence (outflow)
        # Negative = Convergence (inflow / updraft feeding)
        self.divergence = du_dx + dv_dy

        # Convective Shear Deformation rate (1/h)
        self.deformation = np.sqrt((du_dx - dv_dy) ** 2 + (dv_dx + du_dy) ** 2)

    def extract_cell_flow(self, mask: np.ndarray) -> Dict[str, float]:
        """
        Extracts aggregated kinematic and fluid flow statistics within a storm cell mask.
        """
        if np.sum(mask) == 0:
            return {
                "mean_flow_speed_kmh": 0.0,
                "peak_flow_speed_kmh": 0.0,
                "flow_bearing_deg": 0.0,
                "mean_vorticity_per_hr": 0.0,
                "mean_divergence_per_hr": 0.0,
                "convective_shear_rate": 0.0,
            }

        valid_u = self.u_kmh[mask > 0]
        valid_v = self.v_kmh[mask > 0]
        valid_speed = self.speed_kmh[mask > 0]
        valid_vort = self.vorticity[mask > 0]
        valid_div = self.divergence[mask > 0]
        valid_def = self.deformation[mask > 0]

        mean_u = float(np.mean(valid_u))
        mean_v = float(np.mean(valid_v))
        mean_speed = float(np.mean(valid_speed))
        peak_speed = float(np.max(valid_speed))

        # Compass bearing: 0 deg = North, 90 deg = East
        bearing = float(np.degrees(np.arctan2(mean_u, mean_v)) % 360.0)

        return {
            "mean_flow_speed_kmh": round(mean_speed, 2),
            "peak_flow_speed_kmh": round(peak_speed, 2),
            "flow_bearing_deg": round(bearing, 1),
            "mean_vorticity_per_hr": round(float(np.mean(valid_vort)), 3),
            "mean_divergence_per_hr": round(float(np.mean(valid_div)), 3),
            "convective_shear_rate": round(float(np.mean(valid_def)), 3),
        }

    def sample_motion_vectors(
        self, step: int = 20, min_speed_kmh: float = 5.0
    ) -> List[Dict[str, Any]]:
        """
        Samples a regular grid of Atmospheric Motion Vectors (AMVs)
        suitable for quiver/streamline visualization on MapLibre / Deck.gl.
        """
        h, w = self.u_px.shape
        vectors = []

        for y in range(step // 2, h, step):
            for x in range(step // 2, w, step):
                speed = self.speed_kmh[y, x]
                if speed >= min_speed_kmh:
                    vectors.append({
                        "x": int(x),
                        "y": int(y),
                        "u_kmh": round(float(self.u_kmh[y, x]), 2),
                        "v_kmh": round(float(self.v_kmh[y, x]), 2),
                        "speed_kmh": round(float(speed), 2),
                        "vorticity": round(float(self.vorticity[y, x]), 3),
                    })

        return vectors


class OpticalFlowTracker:
    """
    Computes dense optical flow between consecutive meteorological radar/satellite frames
    using the Gunnar Farneback algorithm adapted for physical scalar fields.
    """

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        dt_hours: float = 0.25,
        resolution_km: float = 2.5,
    ):
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma
        self.dt_hours = dt_hours
        self.resolution_km = resolution_km
        self.prev_gray: Optional[np.ndarray] = None

    def compute_flow(
        self, current_grid: np.ndarray
    ) -> Optional[AtmosphericMotionField]:
        """
        Computes dense optical flow between previous and current frames.

        Args:
            current_grid: 2D float32 physical values (dBZ or mm/h).

        Returns:
            AtmosphericMotionField object, or None for the initial frame.
        """
        # Convert physical grid (0-75 dBZ) to 8-bit grayscale for Farneback
        norm_grid = np.clip(current_grid / 75.0 * 255.0, 0, 255).astype(np.uint8)

        # Smooth slightly to minimize high-frequency noise
        blurred = cv2.GaussianBlur(norm_grid, (5, 5), 0)

        if self.prev_gray is None:
            self.prev_gray = blurred
            return None

        # Calculate dense optical flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(
            prev=self.prev_gray,
            next=blurred,
            flow=None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=0,
        )

        u_px = flow[..., 0]
        v_px = flow[..., 1]

        self.prev_gray = blurred

        return AtmosphericMotionField(
            u_px=u_px,
            v_px=v_px,
            dt_hours=self.dt_hours,
            resolution_km=self.resolution_km,
        )

    def reset(self):
        """Resets the history for a new sequence."""
        self.prev_gray = None
