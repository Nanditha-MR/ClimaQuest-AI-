export interface ApiErrorBody {
  error_code: string;
  message: string;
  details?: unknown;
  timestamp_utc?: string;
}

export interface SourceAttribution {
  provider: string;
  data_category: string;
  fetched_at_utc: string;
  units: Record<string, string>;
  is_simulated: boolean;
  is_official_warning: boolean;
  notes?: string | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  database: string;
  timestamp_utc: string;
}

export interface ReadinessResponse {
  status: string;
  application: string;
  database: string;
  providers: Record<
    string,
    { status: string; requires_credentials: boolean; credentials_configured: boolean }
  >;
  optional_integrations: Record<string, string>;
  timestamp_utc: string;
}

export interface GeocodingResult {
  external_id?: string | null;
  name: string;
  country?: string | null;
  admin1?: string | null;
  latitude: number;
  longitude: number;
  timezone: string;
  elevation_m?: number | null;
}

export interface LocationOut {
  id: number;
  name: string;
  country?: string | null;
  admin1?: string | null;
  latitude: number;
  longitude: number;
  timezone: string;
  elevation_m?: number | null;
  external_id?: string | null;
  source_provider: string;
  is_saved: boolean;
  created_at_utc: string;
}

export interface LocationCreate {
  name: string;
  country?: string | null;
  admin1?: string | null;
  latitude: number;
  longitude: number;
  timezone?: string;
  elevation_m?: number | null;
  external_id?: string | null;
  is_saved?: boolean;
}

export interface WeatherConditions {
  timestamp_utc?: string;
  temperature_c?: number | null;
  apparent_temperature_c?: number | null;
  humidity_pct?: number | null;
  precipitation_mm?: number | null;
  wind_speed_kmh?: number | null;
  wind_gusts_kmh?: number | null;
  wind_direction_deg?: number | null;
  pressure_hpa?: number | null;
  cloud_cover_pct?: number | null;
  solar_radiation_wm2?: number | null;
  quality_flag?: string;
  quality_notes?: string | null;
}

export interface LocationCompareResponse {
  locations_compared: number;
  compared_at_utc: string;
  items: Array<{
    location: LocationOut;
    latest_conditions: WeatherConditions | null;
    provider_status: string;
    error?: string | null;
  }>;
}

export interface LiveMonitorResponse {
  mode: string;
  location: LocationOut;
  latest_provider_conditions: WeatherConditions | null;
  attribution: SourceAttribution;
  recent_24h_series: WeatherConditions[];
  observation_distinction_note: string;
}

export interface VariableStats {
  count: number;
  missing: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  p10: number | null;
  median: number | null;
  p90: number | null;
  p95: number | null;
  p99: number | null;
  max: number | null;
}

export interface HistoricalExplorerResponse {
  mode: string;
  location: LocationOut;
  start_date: string;
  end_date: string;
  attribution: SourceAttribution;
  quality_summary: {
    total_records: number;
    missing_counts: Record<string, number>;
    completeness_ratio: Record<string, number>;
    rejected_value_count: number;
  };
  statistics: Record<string, VariableStats>;
  seasonal_patterns: Array<Record<string, unknown>>;
  hourly_series: Array<Record<string, unknown>>;
  daily_series: Array<Record<string, unknown>>;
}

export interface ForecastExplorerResponse {
  mode: string;
  location: LocationOut;
  issue_time_utc: string;
  forecast_days: number;
  attribution: SourceAttribution;
  hourly_forecast: Array<Record<string, unknown>>;
  daily_forecast: Array<Record<string, unknown>>;
  uncertainty_note: string;
}

export interface ContributingFeature {
  feature: string;
  standardized_deviation?: number | null;
  observed_value?: number | null;
  reference_mean?: number | null;
  reference_std?: number | null;
  residual_mse?: number | null;
  contribution_note?: string | null;
}

export interface AnomalyOut {
  event_uid: string;
  storm_dna_uid?: string | null;
  location_id: number;
  anomaly_type: string;
  detected_at_utc: string;
  start_time_utc: string;
  end_time_utc: string;
  intensity_score: number;
  deviation_value: number;
  variables: string[];
  historical_context: Record<string, unknown>;
  top_contributing_features?: ContributingFeature[] | null;
  anomaly_strength?: number | null;
  score_type?: string | null;
  detection_method: string;
  confidence: number;
  explanation: string;
  status: string;
  non_disaster_disclaimer: string;
}

export interface StormDNAOut {
  event_uid: string;
  anomaly_event_id?: number | null;
  linked_anomaly_uid?: string | null;
  location_id: number;
  event_type: string;
  region_label: string;
  start_time_utc: string;
  latest_time_utc: string;
  intensity_peak: number;
  duration_hours: number;
  trend_status: string;
  movement_speed_kmh: number | null;
  movement_direction_deg: number | null;
  movement_compass?: string | null;
  affected_area_sqkm: number | null;
  spatial_data_available: boolean;
  spatial_data_note: string;
  variables_involved: string[];
  historical_context: Record<string, unknown>;
  detection_confidence: number;
  timeline: Array<{
    timestamp_utc: string;
    stage: string;
    intensity?: number | null;
    area_sqkm?: number | null;
    movement_speed_kmh?: number | null;
    note?: string;
  }>;
  linked_cv_detections: Array<Record<string, unknown>>;
  summary: string;
  representation_note: string;
}

export interface StormDNACompareResponse {
  target_event_uid: string;
  event_type: string;
  target_intensity_peak: number;
  target_duration_hours: number;
  comparable_events: Array<{
    event_uid: string;
    region_label: string;
    intensity_peak: number;
    duration_hours: number;
    trend_status: string;
  }>;
}

export interface HazardAssessmentOut {
  id?: number | null;
  location_id: number;
  category: string;
  risk_level: string;
  risk_score: number;
  evidence: Record<string, number | string | null>;
  variables_involved: string[];
  period_start_utc: string;
  period_end_utc: string;
  explanation: string;
  limitations: string;
  is_official_warning: boolean;
  assessed_at_utc: string;
}

export interface HazardDashboardOut {
  location_id: number;
  location_name: string;
  assessed_at_utc: string;
  analytical_assessments: HazardAssessmentOut[];
  official_advisories: {
    available: boolean;
    provider?: string;
    coverage_note?: string;
    alerts?: Array<Record<string, unknown>>;
  };
  ml_hazard_predictions?: {
    available: boolean;
    model_name?: string;
    model_version?: string;
    label_source?: string;
    supervision_disclaimer?: string;
    reason?: string;
    predictions?: Record<string, { elevated_risk_probability: number; predicted_class: string }>;
  } | null;
  distinction_notice: string;
}

export interface AutopsyResponse {
  location_id: number;
  variable: string;
  unit: string;
  source_provider: string;
  model_name: string;
  lead_time_hours: number;
  sample_count: number;
  mae: number;
  rmse: number;
  bias: number;
  explanation: string;
  limitations: string;
  aligned_series: Array<{
    valid_time_utc: string;
    issue_time_utc?: string;
    lead_time_hours: number;
    forecast_value: number;
    observed_value?: number;
    reference_value?: number;
    error: number;
  }>;
}

export interface AutopsyHistoryItem {
  id: number;
  location_id: number;
  variable: string;
  source_provider: string;
  model_name: string;
  lead_time_hours: number | null;
  sample_count: number;
  mae: number;
  rmse: number;
  bias: number;
  verified_at_utc: string;
}

export interface UncertaintyResponse {
  location_id: number;
  variable: string;
  analyzed_at_utc: string;
  distinct_forecast_runs: number;
  model_disagreement_available: boolean;
  agreement_level: string;
  reason?: string | null;
  summary?: {
    overlapping_valid_hours: number;
    mean_std_dev: number;
    max_range: number;
  } | null;
  spread_series: Array<{
    valid_time_utc: string;
    member_count: number;
    mean: number;
    min: number;
    max: number;
    range: number;
    std_dev: number;
    p10: number;
    p50: number;
    p90: number;
  }>;
  independent_model_count?: number;
  independent_models?: string[];
  calibrated_intervals?: {
    available: boolean;
    model_name?: string;
    model_version?: string;
    coverage_metrics?: Record<
      string,
      {
        nominal_coverage: number;
        empirical_coverage: number;
        mean_interval_width: number;
        half_width_global: number;
      }
    >;
    next_step_interval_24h?: {
      valid_time_utc: string;
      point_mean: number;
      interval_80?: { lower: number; upper: number; half_width: number; interval_width: number } | null;
      interval_90?: { lower: number; upper: number; half_width: number; interval_width: number } | null;
    } | null;
  } | null;
  separation_note: string;
}

export interface ScenarioRequest {
  location_id: number;
  baseline_hours: number;
  temperature_delta_c: number;
  precipitation_multiplier: number;
  wind_delta_kmh: number;
  pressure_delta_hpa: number;
  scenario_name: string;
}

export interface ScenarioResponse {
  mode: string;
  is_simulated: boolean;
  simulation_disclaimer: string;
  scenario_name: string;
  location: LocationOut;
  parameters: ScenarioRequest;
  baseline_summary: Record<string, VariableStats>;
  simulated_summary: Record<string, VariableStats>;
  simulated_hazards: HazardAssessmentOut[];
  simulated_series: Array<Record<string, unknown>>;
}

export interface AlertOut {
  alert_uid: string;
  location_id: number;
  source_type: string;
  severity: string;
  category: string;
  title: string;
  message: string;
  evidence: Record<string, unknown>;
  threshold_used: string;
  is_official_warning: boolean;
  triggered_at_utc: string;
  acknowledged: boolean;
}

export interface ProviderStatusOut {
  provider_key: string;
  name: string;
  category: string;
  base_url: string;
  requires_credentials: boolean;
  credential_env_vars?: string | null;
  credentials_configured: boolean;
  status: string;
  last_checked_at_utc?: string | null;
  last_success_at_utc?: string | null;
  last_error?: string | null;
  notes?: string | null;
}

export interface DataQualityResponse {
  location_id: number;
  location_name: string;
  total_records: number;
  missing_counts: Record<string, number>;
  invalid_or_suspect_records: number;
  completeness_ratio: Record<string, number>;
  providers: string[];
  data_categories: string[];
  period_start_utc?: string | null;
  period_end_utc?: string | null;
  units: Record<string, string>;
}

export interface WarningSourceEntry {
  source_key: string;
  name: string;
  coverage: string;
  official_classification: string;
  api_url: string;
  integrated: boolean;
  requires_credentials: boolean;
  notes: string;
}

export interface CombinedAdvisoriesResponse {
  retrieved_at_utc: string;
  official_national_warnings: {
    available: boolean;
    provider?: string;
    coverage_note?: string;
    alerts?: Array<Record<string, unknown>>;
  };
  supplementary_global_events: {
    available: boolean;
    provider?: string;
    retrieved_at_utc?: string;
    coverage_note?: string;
    events?: Array<Record<string, unknown>>;
  };
  coverage_disclaimer: string;
}

export interface DashboardOverviewResponse {
  generated_at_utc: string;
  counts: {
    total_locations: number;
    saved_locations: number;
    weather_records: number;
    forecast_runs: number;
    anomalies_detected: number;
    storm_dna_profiles: number;
    hazard_assessments: number;
    active_analytical_alerts: number;
  };
  saved_locations: Array<{
    id: number;
    name: string;
    country?: string | null;
    latitude: number;
    longitude: number;
    timezone: string;
  }>;
  recent_anomalies: Array<{
    event_uid: string;
    location_id: number;
    anomaly_type: string;
    intensity_score: number;
    detected_at_utc: string;
  }>;
  active_alerts: Array<{
    alert_uid: string;
    location_id: number;
    severity: string;
    title: string;
    is_official_warning: boolean;
    triggered_at_utc: string;
  }>;
  provider_summary: Array<{
    provider_key: string;
    status: string;
    credentials_configured: boolean;
  }>;
}

export interface EventEvolutionListItem {
  storm_dna_uid: string;
  anomaly_event_uid?: string | null;
  location_id: number;
  event_type: string;
  trend_status: string;
  intensity_peak: number;
  duration_hours: number;
  start_time_utc: string;
  latest_time_utc: string;
  timeline_steps: number;
}

export interface EventEvolutionDetail {
  storm_dna: StormDNAOut;
  related_hazards: Array<{
    id: number;
    category: string;
    risk_level: string;
    risk_score: number;
    assessed_at_utc: string;
  }>;
  related_alerts: Array<{
    alert_uid: string;
    severity: string;
    title: string;
    acknowledged: boolean;
    triggered_at_utc: string;
  }>;
}

export interface CVModelStatus {
  model_available: boolean;
  model_trained: boolean;
  artifact_version: string | null;
  training_dataset: string | null;
  input_channels: string[];
  input_dimensions: number[];
  selected_threshold?: number | null;
  evaluation_metrics?: Record<string, unknown> | null;
  inference_device: string;
  georeferencing_supported: boolean;
  status_note?: string;
  supervision_note?: string;
}

export interface CVDetectionRecord {
  id: number;
  external_event_ref: string | null;
  location_id: number | null;
  timestamp_utc: string;
  latitude: number;
  longitude: number;
  region_geojson?: Record<string, unknown> | null;
  area_sqkm?: number | null;
  intensity_estimate?: number | null;
  confidence?: number | null;
  image_reference?: string | null;
  source_label: string;
  created_at_utc: string;
}

export interface CVAnalyzeResponse {
  status: string;
  inference_device: string;
  model_version: string | null;
  threshold_used: number;
  input_metadata: Record<string, unknown>;
  storm_detected: boolean;
  region_count: number;
  total_storm_pixels: number;
  coverage_ratio: number;
  georeferenced: boolean;
  total_area_sqkm: number | null;
  region_geojson: Record<string, unknown> | null;
  regions: Array<Record<string, unknown>>;
  persisted_detection_id: number | null;
  linked_storm_dna_uid: string | null;
  georeferencing_note: string;
  supervision_note: string;
}

export interface AIMLStatusResponse {
  backend_implemented_analytics: string[];
  autoencoder_model: {
    implemented: boolean;
    trained: boolean;
    evaluated: boolean;
    available_for_inference: boolean;
    model_name?: string;
    model_version?: string;
    trained_at_utc?: string;
    feature_names?: string[];
    training_samples?: number;
    validation_samples?: number;
    test_samples?: number;
    selected_threshold?: number;
    validation_metrics?: Record<string, unknown>;
    test_metrics?: Record<string, unknown>;
    status_note?: string;
  };
  member3_models?: {
    ml_hazard_classifier?: {
      implemented: boolean;
      trained: boolean;
      evaluated: boolean;
      available_for_inference: boolean;
      model_name?: string;
      model_version?: string;
      label_source?: string;
      training_samples?: number;
      validation_samples?: number;
      test_samples?: number;
    };
    ensemble_uncertainty_calibrator?: {
      implemented: boolean;
      trained: boolean;
      evaluated: boolean;
      available_for_inference: boolean;
      model_name?: string;
      model_version?: string;
    };
  };
  member3_external_model_hooks: Record<string, string>;
  endpoints: Record<string, string>;
}

export interface HazardBacktestWindow {
  window_start_utc: string;
  window_end_utc: string;
  calibration_mode: string;
  baseline_sample_count: number;
  baseline_date_range: string | null;
  scores: Record<string, { risk_level: string; risk_score: number }>;
}

export interface HazardBacktestResponse {
  location_id: number;
  location_name: string;
  total_historical_hours: number;
  window_hours: number;
  windows_evaluated: number;
  windows: HazardBacktestWindow[];
  scientific_disclaimer: string;
}

export interface MultiLeadMetricsBucket {
  status?: string;
  lead_time_hours?: number;
  sample_count: number;
  pending_future_count?: number;
  unavailable_count?: number;
  reference_data_category?: string;
  mae?: number;
  rmse?: number;
  bias?: number;
  mape?: number | null;
  mape_note?: string | null;
  reason?: string | null;
}

export interface MultiLeadComparisonResponse {
  location_id: number;
  location_name: string;
  variable: string;
  unit: string;
  cutoff_utc: string;
  previous_runs_by_lead: Record<string, MultiLeadMetricsBucket>;
  local_archive_verification: {
    reference_data_category: string;
    total_aligned_samples: number;
    pending_future_count: number;
    unavailable_count: number;
    lead_time_breakdown: Record<string, MultiLeadMetricsBucket>;
  };
}
