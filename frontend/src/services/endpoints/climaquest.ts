import { apiClient } from '../api/client';
import type {
  AIMLStatusResponse,
  AlertOut,
  AnomalyOut,
  AutopsyHistoryItem,
  AutopsyResponse,
  CVAnalyzeResponse,
  CVDetectionRecord,
  CVModelStatus,
  CombinedAdvisoriesResponse,
  DashboardOverviewResponse,
  DataQualityResponse,
  EventEvolutionDetail,
  EventEvolutionListItem,
  ForecastExplorerResponse,
  GeocodingResult,
  HazardAssessmentOut,
  HazardBacktestResponse,
  HazardDashboardOut,
  HealthResponse,
  HistoricalExplorerResponse,
  LiveMonitorResponse,
  LocationCompareResponse,
  LocationCreate,
  LocationOut,
  MultiLeadComparisonResponse,
  ProviderStatusOut,
  ReadinessResponse,
  ScenarioRequest,
  ScenarioResponse,
  StormDNACompareResponse,
  StormDNAOut,
  UncertaintyResponse,
  WarningSourceEntry,
} from '../../types/api';

export const cqApi = {
  health: async () => (await apiClient.get<HealthResponse>('/health')).data,
  readiness: async () => (await apiClient.get<ReadinessResponse>('/health/ready')).data,
  overview: async () => (await apiClient.get<DashboardOverviewResponse>('/dashboard/overview')).data,

  // Locations
  listLocations: async (savedOnly = false) =>
    (await apiClient.get<LocationOut[]>('/locations', { params: { saved_only: savedOnly } })).data,
  searchLocations: async (q: string, count = 8) =>
    (await apiClient.get<GeocodingResult[]>('/locations/search', { params: { q, count } })).data,
  createLocation: async (payload: LocationCreate) =>
    (await apiClient.post<LocationOut>('/locations', payload)).data,
  registerByCoords: async (lat: number, lon: number, name?: string, isSaved = true) =>
    (
      await apiClient.post<LocationOut>('/locations/by-coordinates', null, {
        params: { latitude: lat, longitude: lon, name: name || undefined, is_saved: isSaved },
      })
    ).data,
  updateLocation: async (id: number, payload: { name?: string; is_saved?: boolean }) =>
    (await apiClient.patch<LocationOut>(`/locations/${id}`, payload)).data,
  deleteLocation: async (id: number) => {
    await apiClient.delete(`/locations/${id}`);
  },
  compareLocations: async (locationIds: number[]) =>
    (await apiClient.post<LocationCompareResponse>('/locations/compare', { location_ids: locationIds })).data,

  // Modes
  liveMonitor: async (id: number) =>
    (await apiClient.get<LiveMonitorResponse>(`/locations/${id}/live`)).data,
  historicalExplorer: async (id: number, startDate?: string, endDate?: string) =>
    (
      await apiClient.get<HistoricalExplorerResponse>(`/locations/${id}/historical`, {
        params: { start_date: startDate || undefined, end_date: endDate || undefined },
      })
    ).data,
  forecastExplorer: async (id: number, forecastDays = 7) =>
    (
      await apiClient.get<ForecastExplorerResponse>(`/locations/${id}/forecast`, {
        params: { forecast_days: forecastDays },
      })
    ).data,
  uncertainty: async (id: number, variable = 'temperature_c', fetchIndependent = false) =>
    (
      await apiClient.get<UncertaintyResponse>(`/locations/${id}/uncertainty`, {
        params: { variable, fetch_independent: fetchIndependent },
      })
    ).data,

  // Intelligence
  listAnomalies: async (locationId?: number) =>
    (
      await apiClient.get<AnomalyOut[]>('/anomalies', {
        params: { location_id: locationId ?? undefined },
      })
    ).data,
  detectAnomalies: async (locationId: number, baselineDays = 30) =>
    (
      await apiClient.post<AnomalyOut[]>(`/anomalies/detect/${locationId}`, null, {
        params: { baseline_days: baselineDays },
      })
    ).data,
  listStormDna: async (locationId?: number) =>
    (
      await apiClient.get<StormDNAOut[]>('/storm-dna', {
        params: { location_id: locationId ?? undefined },
      })
    ).data,
  getStormDna: async (uid: string) =>
    (await apiClient.get<StormDNAOut>(`/storm-dna/${encodeURIComponent(uid)}`)).data,
  compareStormDna: async (uid: string) =>
    (await apiClient.get<StormDNACompareResponse>(`/storm-dna/${encodeURIComponent(uid)}/compare`)).data,
  listEvolution: async (locationId?: number) =>
    (
      await apiClient.get<EventEvolutionListItem[]>('/events/evolution', {
        params: { location_id: locationId ?? undefined },
      })
    ).data,
  getEvolution: async (uid: string) =>
    (await apiClient.get<EventEvolutionDetail>(`/events/${encodeURIComponent(uid)}/evolution`)).data,

  // Hazards, Autopsy, Scenarios, Alerts
  listHazards: async (locationId?: number) =>
    (
      await apiClient.get<HazardAssessmentOut[]>('/hazards', {
        params: { location_id: locationId ?? undefined },
      })
    ).data,
  assessHazards: async (locationId: number) =>
    (await apiClient.post<HazardDashboardOut>(`/hazards/assess/${locationId}`)).data,
  backtestHazards: async (locationId: number, windowHours = 72, maxWindows = 8) =>
    (
      await apiClient.get<HazardBacktestResponse>(`/hazards/backtest/${locationId}`, {
        params: { window_hours: windowHours, max_windows: maxWindows },
      })
    ).data,
  runAutopsy: async (payload: {
    location_id: number;
    variable: 'temperature_c' | 'precipitation_mm' | 'wind_speed_kmh';
    past_days: number;
    lead_day: number;
  }) => (await apiClient.post<AutopsyResponse>('/autopsy/run', payload)).data,
  multiLeadAutopsy: async (
    locationId: number,
    variable: 'temperature_c' | 'precipitation_mm' | 'wind_speed_kmh' = 'temperature_c',
    pastDays = 7
  ) =>
    (
      await apiClient.get<MultiLeadComparisonResponse>(`/autopsy/multi-lead/${locationId}`, {
        params: { variable, past_days: pastDays },
      })
    ).data,
  autopsyHistory: async (locationId?: number) =>
    (
      await apiClient.get<AutopsyHistoryItem[]>('/autopsy/history', {
        params: { location_id: locationId ?? undefined },
      })
    ).data,
  runScenario: async (payload: ScenarioRequest) =>
    (await apiClient.post<ScenarioResponse>('/scenarios/run', payload)).data,
  listAlerts: async (locationId?: number, activeOnly = false) =>
    (
      await apiClient.get<AlertOut[]>('/alerts', {
        params: { location_id: locationId ?? undefined, active_only: activeOnly },
      })
    ).data,
  acknowledgeAlert: async (uid: string) =>
    (await apiClient.patch<AlertOut>(`/alerts/${encodeURIComponent(uid)}/acknowledge`)).data,

  // Providers, Warnings, Data Quality & Integrations
  listProviders: async () => (await apiClient.get<ProviderStatusOut[]>('/providers')).data,
  dataQuality: async (locationId: number) =>
    (await apiClient.get<DataQualityResponse>(`/data-quality/${locationId}`)).data,
  warningSources: async () => (await apiClient.get<WarningSourceEntry[]>('/warnings/sources')).data,
  combinedAdvisories: async (lat: number, lon: number) =>
    (
      await apiClient.get<CombinedAdvisoriesResponse>('/warnings/advisories', {
        params: { latitude: lat, longitude: lon },
      })
    ).data,
  aimlStatus: async () => (await apiClient.get<AIMLStatusResponse>('/aiml/status')).data,
  cvStatus: async () => (await apiClient.get<CVModelStatus>('/cv/status')).data,
  listCvDetections: async (eventUid?: string, locationId?: number) =>
    (
      await apiClient.get<CVDetectionRecord[]>('/cv/detections', {
        params: { event_uid: eventUid ?? undefined, location_id: locationId ?? undefined },
      })
    ).data,
  analyzeCvImage: async (formData: FormData) =>
    (
      await apiClient.post<CVAnalyzeResponse>('/cv/analyze', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
    ).data,
};
