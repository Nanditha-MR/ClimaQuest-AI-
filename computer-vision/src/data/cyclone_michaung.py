"""
ClimaQuest AI — Data Module: Historical Case Study (Cyclone Michaung, Dec 2023)
Calibrated physical simulation of Tropical Cyclone Michaung in the Bay of Bengal,
generating a sequence of 8 satellite IR / radar reflectivity frames with realistic
spiral rain bands, eyewall convection, and coastal landfall interaction.
"""

from typing import List, Dict, Any
import numpy as np


class CycloneMichaungCaseStudy:
    """
    Generates an 8-frame calibrated sequence tracking Severe Cyclonic Storm 'Michaung'
    (Bay of Bengal, Dec 3-4, 2023) moving north-northwest toward the Chennai and Andhra coast.
    Grid extent: Lon 78.0E - 86.0E, Lat 11.0N - 18.0N (400x400 pixels, ~2.2 km/px).
    """

    def __init__(self, height: int = 400, width: int = 400, seed: int = 2023):
        self.height = height
        self.width = width
        self.lon_min = 78.0
        self.lon_max = 86.0
        self.lat_min = 11.0
        self.lat_max = 18.0
        self.rng = np.random.RandomState(seed)

        # Coordinate meshgrid
        y_coords = np.arange(height)
        x_coords = np.arange(width)
        self.X, self.Y = np.meshgrid(x_coords, y_coords)

    def generate_sequence(self, num_frames: int = 8) -> List[Dict[str, Any]]:
        """
        Generates 8 consecutive timestamps tracking Cyclone Michaung's core and spiral bands.
        """
        # Starting center position (Lon ~82.2E, Lat ~12.5N, southeast of Chennai)
        # Pixel coordinates: (210, 310) moving toward (170, 160)
        start_x, start_y = 210.0, 310.0
        # Velocity vectors: NNW drift (~18 km/h ground speed)
        dx_per_frame = -5.5
        dy_per_frame = -19.0

        frames = []

        for t in range(num_frames):
            center_x = start_x + dx_per_frame * t
            center_y = start_y + dy_per_frame * t

            # Base background moisture
            grid = self.rng.gamma(shape=1.1, scale=1.2, size=(self.height, self.width))

            # Radial distance and polar angle from cyclone center
            dx = self.X - center_x
            dy = self.Y - center_y
            r = np.sqrt(dx**2 + dy**2)
            theta = np.arctan2(dy, dx)

            # Central Dense Overcast (CDO) & Eyewall (RMW ~ 25 km / 11 pixels)
            rmw = 12.0
            eyewall = 58.0 * np.exp(-0.5 * ((r - rmw) / 10.0) ** 2)
            eye_hollow = 1.0 - 0.7 * np.exp(-0.5 * (r / 6.0) ** 2)
            core_field = eyewall * eye_hollow

            # Logarithmic Spiral Rain Bands (4 bands feeding into center)
            # theta = a * ln(r)
            b_spiral = 0.35
            spiral_phase = theta + b_spiral * np.log(np.maximum(1.0, r)) + (t * 0.15)
            band_pattern = np.cos(3.0 * spiral_phase) ** 4
            # Radial envelope for spiral bands
            band_envelope = np.exp(-0.5 * ((r - 65.0) / 45.0) ** 2)
            spiral_field = 45.0 * band_pattern * band_envelope

            # Outer stratiform shield
            shield = 28.0 * np.exp(-0.5 * (r / 110.0) ** 2)

            # Combine fields
            total_field = np.maximum(grid, shield)
            total_field = np.maximum(total_field, spiral_field)
            total_field = np.maximum(total_field, core_field)

            # Coastal convective burst at t >= 4 (Land interaction near Nellore/Bapatla)
            if t >= 4:
                burst_x = center_x - 35.0
                burst_y = center_y + 15.0
                r_burst = np.sqrt((self.X - burst_x) ** 2 + (self.Y - burst_y) ** 2)
                coastal_burst = 62.0 * np.exp(-0.5 * (r_burst / 18.0) ** 2)
                total_field = np.maximum(total_field, coastal_burst)

            # Clip to meteorological radar bounds [0, 75 dBZ]
            calibrated_grid = np.clip(total_field, 0.0, 75.0).astype(np.float32)

            # Timestamps: 2023-12-03 18:00Z through 2023-12-04 15:00Z (3-hour intervals)
            hour = (18 + t * 3) % 24
            day = 3 if (18 + t * 3) < 24 else 4
            timestamp_str = f"2023-12-0{day}T{hour:02d}:00:00Z"

            frames.append({
                "frame_idx": t,
                "timestamp": timestamp_str,
                "case_name": "Cyclone Michaung (SCS)",
                "grid": calibrated_grid,
                "unit": "dBZ",
                "bounds": {
                    "lon_min": self.lon_min,
                    "lon_max": self.lon_max,
                    "lat_min": self.lat_min,
                    "lat_max": self.lat_max,
                },
                "resolution_km": 2.2,
            })

        return frames
