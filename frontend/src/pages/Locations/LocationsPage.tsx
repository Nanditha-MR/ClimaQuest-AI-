import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Compass, MapPin, Search, Trash2 } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, PageHeader } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTemp, formatWind } from '../../utils/units';

export function LocationsPage() {
  const { selectedLocationId, setSelectedLocationId, tempUnit, windUnit } = useAppStore();
  const [latInput, setLatInput] = useState('');
  const [lonInput, setLonInput] = useState('');
  const [nameInput, setNameInput] = useState('');
  const [cityQuery, setCityQuery] = useState('');
  const [geoError, setGeoError] = useState<string | null>(null);
  const queryClient = useQueryClient();

  const searchMutation = useMutation({
    mutationFn: (q: string) => cqApi.searchLocations(q, 8),
  });

  const selectGlobalCityMutation = useMutation({
    mutationFn: (item: {
      name: string;
      country?: string | null;
      admin1?: string | null;
      latitude: number;
      longitude: number;
      timezone: string;
      elevation_m?: number | null;
      external_id?: string | null;
    }) =>
      cqApi.createLocation({
        name: item.name,
        country: item.country ?? null,
        admin1: item.admin1 ?? null,
        latitude: item.latitude,
        longitude: item.longitude,
        timezone: item.timezone,
        elevation_m: item.elevation_m ?? null,
        external_id: item.external_id ?? null,
        is_saved: true,
      }),
    onSuccess: (loc) => {
      void queryClient.invalidateQueries({ queryKey: ['locations'] });
      setSelectedLocationId(loc.id);
    },
  });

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

      {/* Browse Any Location Worldwide */}
      <div className="cq-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-cq-text">Browse Any Location Worldwide</h2>
            <p className="text-xs text-cq-muted">Search any city, region, or country globally and inspect its coordinates, timezone, and live weather without pre-saving clutter.</p>
          </div>
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (cityQuery.trim().length >= 2) searchMutation.mutate(cityQuery.trim());
          }}
          className="flex flex-wrap gap-2"
        >
          <input
            type="text"
            value={cityQuery}
            onChange={(e) => setCityQuery(e.target.value)}
            placeholder="Search Tokyo, London, New York, Cairo, Sydney..."
            className="cq-input flex-1 min-w-[220px] text-xs"
          />
          <button
            type="submit"
            disabled={searchMutation.isPending || cityQuery.trim().length < 2}
            className="cq-btn-primary inline-flex items-center gap-1.5 text-xs"
          >
            <Search className="h-3.5 w-3.5" />
            {searchMutation.isPending ? 'Searching...' : 'Search World'}
          </button>
        </form>
        {searchMutation.data && (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4 pt-1">
            {searchMutation.data.map((item, idx) => (
              <div key={`${item.name}-${idx}`} className="rounded-lg border border-slate-700/35 bg-cq-bg2/60 p-3 text-xs space-y-1.5">
                <div className="font-semibold text-cq-text">{item.name}</div>
                <div className="text-cq-muted">{[item.admin1, item.country].filter(Boolean).join(', ') || 'Global Point'}</div>
                <div className="font-mono text-[11px] text-cq-cyan">
                  {item.latitude.toFixed(3)}, {item.longitude.toFixed(3)} • {item.timezone}
                </div>
                <button
                  onClick={() => selectGlobalCityMutation.mutate(item)}
                  disabled={selectGlobalCityMutation.isPending}
                  className="cq-btn-secondary w-full py-1 text-[11px]"
                >
                  {selectGlobalCityMutation.isPending ? 'Opening...' : 'Monitor Location'}
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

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
