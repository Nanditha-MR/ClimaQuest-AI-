import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Compass, MapPin, Trash2 } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, PageHeader } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTemp, formatWind } from '../../utils/units';

export function LocationsPage() {
  const { selectedLocationId, setSelectedLocationId, tempUnit, windUnit } = useAppStore();
  const [latInput, setLatInput] = useState('');
  const [lonInput, setLonInput] = useState('');
  const [nameInput, setNameInput] = useState('');
  const [geoError, setGeoError] = useState<string | null>(null);
  const queryClient = useQueryClient();

  const locationsQuery = useQuery({
    queryKey: ['locations'],
    queryFn: () => cqApi.listLocations(false),
  });

  const addMutation = useMutation({
    mutationFn: () =>
      cqApi.registerByCoords(Number(latInput), Number(lonInput), nameInput.trim() || undefined, true),
    onSuccess: (loc) => {
      void queryClient.invalidateQueries({ queryKey: ['locations'] });
      setSelectedLocationId(loc.id);
      setLatInput('');
      setLonInput('');
      setNameInput('');
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => cqApi.deleteLocation(id),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ['locations'] }),
  });

  const compareMutation = useMutation({
    mutationFn: (ids: number[]) => cqApi.compareLocations(ids),
  });

  const handleUseBrowserGeo = () => {
    setGeoError(null);
    if (!navigator.geolocation) {
      setGeoError('Browser geolocation is not supported on this device.');
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLatInput(pos.coords.latitude.toFixed(4));
        setLonInput(pos.coords.longitude.toFixed(4));
        setNameInput('My Current Location');
      },
      () => {
        setGeoError('Location permission denied. Enter latitude/longitude manually or use the top search bar.');
      }
    );
  };

  const locations = locationsQuery.data ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Saved Global Locations"
        subtitle="Add coordinates worldwide, use browser geolocation, manage bookmarks, and compare latest conditions."
        actions={
          locations.length >= 2 && (
            <button
              onClick={() => compareMutation.mutate(locations.slice(0, 6).map((l) => l.id))}
              disabled={compareMutation.isPending}
              className="cq-btn-secondary"
            >
              {compareMutation.isPending ? 'Comparing...' : 'Compare All Saved'}
            </button>
          )
        }
      />

      {/* Add by Coordinates */}
      <div className="cq-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-cq-text">Add Location by Coordinates</h2>
          <button onClick={handleUseBrowserGeo} className="cq-btn-secondary inline-flex items-center gap-1.5 text-xs">
            <Compass className="h-3.5 w-3.5" />
            Use Browser Geolocation
          </button>
        </div>
        {geoError && <p className="text-xs text-cq-amber">{geoError}</p>}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <input value={nameInput} onChange={(e) => setNameInput(e.target.value)} placeholder="Name (optional)" className="cq-input" />
          <input value={latInput} onChange={(e) => setLatInput(e.target.value)} placeholder="Latitude (-90 to 90)" type="number" step="any" className="cq-input" />
          <input value={lonInput} onChange={(e) => setLonInput(e.target.value)} placeholder="Longitude (-180 to 180)" type="number" step="any" className="cq-input" />
          <button
            onClick={() => addMutation.mutate()}
            disabled={!latInput || !lonInput || addMutation.isPending}
            className="cq-btn-primary"
          >
            {addMutation.isPending ? 'Saving...' : 'Save Location'}
          </button>
        </div>
        {addMutation.isError && <ErrorState error={addMutation.error} />}
      </div>

      {/* Location List */}
      {locationsQuery.isLoading ? (
        <LoadingState label="Loading saved locations..." />
      ) : locationsQuery.isError ? (
        <ErrorState error={locationsQuery.error} onRetry={() => void locationsQuery.refetch()} />
      ) : locations.length === 0 ? (
        <EmptyState title="No saved locations" description="Search a city in the top bar or enter coordinates above to get started." />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {locations.map((loc) => {
            const active = loc.id === selectedLocationId;
            return (
              <div key={loc.id} className={`cq-card p-4 space-y-2 ${active ? 'border-cq-cyan/60' : ''}`}>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 font-semibold text-cq-text">
                      <MapPin className="h-4 w-4 text-cq-cyan" />
                      {loc.name}
                    </div>
                    <div className="text-xs text-cq-muted">
                      {[loc.admin1, loc.country].filter(Boolean).join(', ') || 'Metadata pending'}
                    </div>
                  </div>
                  <button
                    onClick={() => deleteMutation.mutate(loc.id)}
                    aria-label={`Delete ${loc.name}`}
                    className="rounded p-1 text-cq-muted hover:bg-cq-coral/15 hover:text-cq-coral"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-1 font-mono text-[11px] text-cq-muted">
                  <span>Lat: {loc.latitude.toFixed(4)}</span>
                  <span>Lon: {loc.longitude.toFixed(4)}</span>
                  <span>TZ: {loc.timezone}</span>
                  <span>Elev: {loc.elevation_m != null ? `${loc.elevation_m}m` : '—'}</span>
                </div>
                <button
                  onClick={() => setSelectedLocationId(loc.id)}
                  className={active ? 'cq-btn-secondary w-full text-xs text-cq-cyan' : 'cq-btn-primary w-full text-xs'}
                >
                  {active ? 'Active Location' : 'Set as Active'}
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Comparison Table */}
      {compareMutation.data && (
        <div className="cq-card p-5">
          <h2 className="mb-3 text-sm font-semibold text-cq-text">Global Location Comparison</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-700/40 text-cq-muted">
                <tr>
                  <th className="py-2 pr-3">Location</th>
                  <th className="py-2 pr-3">Temperature</th>
                  <th className="py-2 pr-3">Wind</th>
                  <th className="py-2 pr-3">Humidity</th>
                  <th className="py-2 pr-3">Pressure</th>
                  <th className="py-2">Provider Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-700/25">
                {compareMutation.data.items.map((item) => (
                  <tr key={item.location.id}>
                    <td className="py-2.5 pr-3 font-medium text-cq-text">{item.location.name}</td>
                    <td className="py-2.5 pr-3 font-mono">{formatTemp(item.latest_conditions?.temperature_c, tempUnit)}</td>
                    <td className="py-2.5 pr-3 font-mono">{formatWind(item.latest_conditions?.wind_speed_kmh, windUnit)}</td>
                    <td className="py-2.5 pr-3 font-mono">{item.latest_conditions?.humidity_pct != null ? `${item.latest_conditions.humidity_pct}%` : '—'}</td>
                    <td className="py-2.5 pr-3 font-mono">{item.latest_conditions?.pressure_hpa != null ? `${item.latest_conditions.pressure_hpa} hPa` : '—'}</td>
                    <td className="py-2.5 text-cq-teal">{item.provider_status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
