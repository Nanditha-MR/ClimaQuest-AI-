# ClimaQuest AI — Frontend Dashboard

React + TypeScript + Vite + Tailwind CSS command-center dashboard connected to the ClimaQuest AI FastAPI backend.

## Setup & Run (Windows PowerShell)

```powershell
cd C:\Users\Lenovo\OneDrive\Desktop\ClimaQuest-AI-NEW\frontend
Copy-Item .env.example .env
npm.cmd install
npm.cmd run dev
```

Open **http://127.0.0.1:5173** while the FastAPI backend is running on **http://127.0.0.1:8000**.

## Build & Typecheck

```powershell
npm.cmd run typecheck
npm.cmd run build
```

## Pages Implemented
- Overview, Live Monitor, Global Weather Map (Leaflet), Historical Explorer, Forecast Explorer (+ Uncertainty), Anomaly Intelligence, Storm DNA (supports both `DNA-...` and `ANM-...` UIDs), Hazard Analysis, Forecast Autopsy Lab, Scenario Explorer (`is_simulated=true`), Alerts & Warnings (strictly separating Analytical Alerts, Official NOAA NWS Warnings, and Supplementary GDACS Events), Locations & Comparison, Data Sources & Data Quality, and Settings.
