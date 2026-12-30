"""
ClimaQuest AI — Vision Module: Historical Storm DNA Memory & Analogue Retrieval
Connects Engine 1 (Vision) with Engine 5 (Forecast Memory):
Performs vector similarity search across historical extreme weather cases
to retrieve twin events, past model errors, and forecast autopsy lessons.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from .storm_dna import StormDNA


class HistoricalCaseRecord:
    """Represents an archived historical extreme-weather event with Forecast Autopsy notes."""

    def __init__(
        self,
        case_id: str,
        name: str,
        date: str,
        region: str,
        archetype: str,
        dna_vector: np.ndarray,
        forecast_autopsy: Dict[str, Any],
    ):
        self.case_id = case_id
        self.name = name
        self.date = date
        self.region = region
        self.archetype = archetype
        self.dna_vector = np.array(dna_vector, dtype=np.float32)
        self.forecast_autopsy = forecast_autopsy

    def distance_to(self, query_dna: StormDNA) -> float:
        """Euclidean distance in Storm DNA space."""
        return float(np.linalg.norm(self.dna_vector - query_dna.vector))

    def similarity_to(self, query_dna: StormDNA) -> float:
        """Cosine similarity in Storm DNA space [0.0 to 1.0]."""
        dot = np.dot(self.dna_vector, query_dna.vector)
        norm_a = np.linalg.norm(self.dna_vector)
        norm_b = np.linalg.norm(query_dna.vector)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(max(0.0, dot / (norm_a * norm_b)))


class HistoricalStormMemoryBank:
    """
    Archive of historical extreme-weather cases across India and tropical regions.
    Provides k-Nearest Neighbor vector search over Storm DNA fingerprints.
    """

    def __init__(self):
        self.records: List[HistoricalCaseRecord] = []
        self._populate_reference_archive()

    def _populate_reference_archive(self):
        """Populates known benchmark historical extreme-weather cases."""
        self.records = [
            HistoricalCaseRecord(
                case_id="HIST-2023-MICH",
                name="Cyclone Michaung (SCS)",
                date="2023-12-04",
                region="Bay of Bengal / Chennai-Andhra Coast",
                archetype="Mesoscale Convective System (MCS)",
                dna_vector=[0.97, 0.74, 0.63, 0.96, 1.00, 0.15, 0.50, 0.06],
                forecast_autopsy={
                    "dominant_error": "Underestimated coastal precipitation by 42% due to coastal convergence stall.",
                    "reliable_model": "ECMWF High-Res (HRES) captured the slow forward speed 36h early.",
                    "unreliable_model": "GFS operational predicted faster northward departure, missing extreme rainfall in Chennai.",
                    "watchpoint_key": "Coastal radar Doppler velocity and 850 hPa moisture flux convergence.",
                },
            ),
            HistoricalCaseRecord(
                case_id="HIST-2023-BIPAR",
                name="Cyclone Biparjoy (VSCS)",
                date="2023-06-15",
                region="Arabian Sea / Saurashtra-Kutch",
                archetype="Severe Supercell",
                dna_vector=[0.88, 0.85, 0.78, 0.52, 0.80, 0.22, 0.60, 0.12],
                forecast_autopsy={
                    "dominant_error": "Track recurvature timing had 18-hour spread across ensemble members.",
                    "reliable_model": "NCMRWF NCUM ensemble mean correctly predicted the landfall near Jakhau Port.",
                    "unreliable_model": "Early GFS members projected landfall toward Pakistan/Sindh.",
                    "watchpoint_key": "Mid-tropospheric subtropical ridge steering winds at 500 hPa.",
                },
            ),
            HistoricalCaseRecord(
                case_id="HIST-2018-SQUALL",
                name="North India Severe Squall Line",
                date="2018-05-02",
                region="Indo-Gangetic Plain / Rajasthan-UP",
                archetype="Squall Line / Linear Multicell",
                dna_vector=[0.45, 0.88, 0.40, 0.92, 0.65, 0.75, 0.90, 0.25],
                forecast_autopsy={
                    "dominant_error": "Convective initiation was forecast 3 hours later than actual occurrence.",
                    "reliable_model": "WRF high-resolution radar assimilation captured the gust front propagation.",
                    "unreliable_model": "Coarse global models smoothed the squall line into light diffuse rain.",
                    "watchpoint_key": "Surface automatic weather station (AWS) temperature drops and pressure jumps.",
                },
            ),
            HistoricalCaseRecord(
                case_id="HIST-2020-AMPH",
                name="Super Cyclone Amphan",
                date="2020-05-20",
                region="Bay of Bengal / West Bengal-Bangladesh",
                archetype="Severe Supercell",
                dna_vector=[0.98, 0.95, 0.88, 0.45, 0.95, 0.35, 0.75, 0.22],
                forecast_autopsy={
                    "dominant_error": "Rapid intensification from Cat-1 to Super Cyclone in 24 hours exceeded forecast rate.",
                    "reliable_model": "IMD operational warning correctly identified Category 5 potential.",
                    "unreliable_model": "Statistical intensity models underestimated rapid intensification peak.",
                    "watchpoint_key": "Ocean Heat Content (OHC > 100 kJ/cm2) and low vertical wind shear.",
                },
            ),
            HistoricalCaseRecord(
                case_id="HIST-2015-CHENNAI",
                name="Chennai Extreme Cloudburst Complex",
                date="2015-12-01",
                region="Tamil Nadu Coastal Plain",
                archetype="Rapidly Intensifying Pulse Cell",
                dna_vector=[0.65, 0.90, 0.75, 0.35, 0.85, 0.08, 0.85, 0.18],
                forecast_autopsy={
                    "dominant_error": "Extreme quasi-stationary convective training band stayed over the city for 14 hours.",
                    "reliable_model": "Local Doppler Weather Radar (DWR) nowcasting.",
                    "unreliable_model": "Global models displaced the main rain core 80 km offshore into the sea.",
                    "watchpoint_key": "Low-level moisture convergence from strong easterly wave.",
                },
            ),
        ]

    def query_analogs(
        self, current_dna: StormDNA, top_k: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Retrieves the top-k most structurally and physically similar historical storms
        using Cosine Similarity and Euclidean Distance in Storm DNA space.
        """
        results = []
        for rec in self.records:
            dist = rec.distance_to(current_dna)
            sim = rec.similarity_to(current_dna)
            results.append({
                "case_id": rec.case_id,
                "name": rec.name,
                "date": rec.date,
                "region": rec.region,
                "archetype": rec.archetype,
                "similarity_score": round(sim, 3),
                "dna_distance": round(dist, 3),
                "forecast_autopsy": rec.forecast_autopsy,
            })

        # Rank by highest similarity score
        results.sort(key=lambda x: x["similarity_score"], reverse=True)
        return results[:top_k]
