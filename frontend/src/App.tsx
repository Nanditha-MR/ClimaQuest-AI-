import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppLayout } from './components/layout/AppLayout';
import { LoadingState } from './components/common/UI';

const OverviewPage = lazy(() => import('./pages/Overview/OverviewPage').then((m) => ({ default: m.OverviewPage })));
const LiveMonitorPage = lazy(() => import('./pages/LiveMonitor/LiveMonitorPage').then((m) => ({ default: m.LiveMonitorPage })));
const GlobalMapPage = lazy(() => import('./pages/GlobalMap/GlobalMapPage').then((m) => ({ default: m.GlobalMapPage })));
const HistoricalExplorerPage = lazy(() => import('./pages/HistoricalExplorer/HistoricalExplorerPage').then((m) => ({ default: m.HistoricalExplorerPage })));
const ForecastExplorerPage = lazy(() => import('./pages/ForecastExplorer/ForecastExplorerPage').then((m) => ({ default: m.ForecastExplorerPage })));
const AnomalyIntelligencePage = lazy(() => import('./pages/AnomalyIntelligence/AnomalyIntelligencePage').then((m) => ({ default: m.AnomalyIntelligencePage })));
const StormDNAPage = lazy(() => import('./pages/StormDNA/StormDNAPage').then((m) => ({ default: m.StormDNAPage })));
const HazardAnalysisPage = lazy(() => import('./pages/HazardAnalysis/HazardAnalysisPage').then((m) => ({ default: m.HazardAnalysisPage })));
const ForecastAutopsyPage = lazy(() => import('./pages/ForecastAutopsy/ForecastAutopsyPage').then((m) => ({ default: m.ForecastAutopsyPage })));
const ScenarioExplorerPage = lazy(() => import('./pages/ScenarioExplorer/ScenarioExplorerPage').then((m) => ({ default: m.ScenarioExplorerPage })));
const AlertsPage = lazy(() => import('./pages/Alerts/AlertsPage').then((m) => ({ default: m.AlertsPage })));
const LocationsPage = lazy(() => import('./pages/Locations/LocationsPage').then((m) => ({ default: m.LocationsPage })));
const DataSourcesPage = lazy(() => import('./pages/DataSources/DataSourcesPage').then((m) => ({ default: m.DataSourcesPage })));
const SettingsPage = lazy(() => import('./pages/Settings/SettingsPage').then((m) => ({ default: m.SettingsPage })));

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            <Route path="/" element={<Suspense fallback={<LoadingState />}><OverviewPage /></Suspense>} />
            <Route path="/live" element={<Suspense fallback={<LoadingState />}><LiveMonitorPage /></Suspense>} />
            <Route path="/map" element={<Suspense fallback={<LoadingState />}><GlobalMapPage /></Suspense>} />
            <Route path="/historical" element={<Suspense fallback={<LoadingState />}><HistoricalExplorerPage /></Suspense>} />
            <Route path="/forecast" element={<Suspense fallback={<LoadingState />}><ForecastExplorerPage /></Suspense>} />
            <Route path="/anomalies" element={<Suspense fallback={<LoadingState />}><AnomalyIntelligencePage /></Suspense>} />
            <Route path="/storm-dna" element={<Suspense fallback={<LoadingState />}><StormDNAPage /></Suspense>} />
            <Route path="/hazards" element={<Suspense fallback={<LoadingState />}><HazardAnalysisPage /></Suspense>} />
            <Route path="/autopsy" element={<Suspense fallback={<LoadingState />}><ForecastAutopsyPage /></Suspense>} />
            <Route path="/scenarios" element={<Suspense fallback={<LoadingState />}><ScenarioExplorerPage /></Suspense>} />
            <Route path="/alerts" element={<Suspense fallback={<LoadingState />}><AlertsPage /></Suspense>} />
            <Route path="/locations" element={<Suspense fallback={<LoadingState />}><LocationsPage /></Suspense>} />
            <Route path="/data-sources" element={<Suspense fallback={<LoadingState />}><DataSourcesPage /></Suspense>} />
            <Route path="/settings" element={<Suspense fallback={<LoadingState />}><SettingsPage /></Suspense>} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
