import { useEffect, useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Bell,
  ChevronLeft,
  ChevronRight,
  CloudLightning,
  Database,
  Dna,
  FlaskConical,
  Globe,
  History,
  LayoutDashboard,
  MapPin,
  Menu,
  RefreshCw,
  Search,
  Settings,
  SlidersHorizontal,
  TrendingUp,
  X,
} from 'lucide-react';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { ClimaQuestLogo } from './ClimaQuestLogo';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/live', label: 'Live Monitor', icon: Activity },
  { to: '/map', label: 'Global Weather Map', icon: Globe },
  { to: '/historical', label: 'Historical Explorer', icon: History },
  { to: '/forecast', label: 'Forecast Explorer', icon: TrendingUp },
  { to: '/anomalies', label: 'Anomaly Intelligence', icon: AlertTriangle },
  { to: '/storm-dna', label: 'Storm DNA', icon: Dna },
  { to: '/hazards', label: 'Hazard Analysis', icon: CloudLightning },
  { to: '/autopsy', label: 'Forecast Autopsy', icon: BarChart3 },
  { to: '/scenarios', label: 'Scenario Explorer', icon: FlaskConical },
  { to: '/alerts', label: 'Alerts & Warnings', icon: Bell },
  { to: '/locations', label: 'Locations', icon: MapPin },
  { to: '/data-sources', label: 'Data Sources', icon: Database },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export function AppLayout() {
  const {
    sidebarCollapsed,
    toggleSidebar,
    selectedLocationId,
    setSelectedLocationId,
  } = useAppStore();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [searchOpen, setSearchOpen] = useState(false);
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const healthQuery = useQuery({
    queryKey: ['backend-health'],
    queryFn: cqApi.health,
    refetchInterval: 60_000,
    staleTime: 30_000,
  });

  const { data: locations = [] } = useQuery({
    queryKey: ['locations'],
    queryFn: () => cqApi.listLocations(false),
    staleTime: 60_000,
  });

  useEffect(() => {
    if (locations.length === 0) return;
    const exists = selectedLocationId !== null && locations.some((l) => l.id === selectedLocationId);
    if (!exists) {
      setSelectedLocationId(locations[0].id);
    }
  }, [locations, selectedLocationId, setSelectedLocationId]);

  useEffect(() => {
    const t = setTimeout(() => setDebouncedQuery(searchQuery.trim()), 300);
    return () => clearTimeout(t);
  }, [searchQuery]);

  const { data: searchResults = [], isFetching: searching } = useQuery({
    queryKey: ['geocode-search', debouncedQuery],
    queryFn: () => cqApi.searchLocations(debouncedQuery, 6),
    enabled: debouncedQuery.length >= 2 && searchOpen,
    staleTime: 60_000,
  });

  const activeLocation = locations.find((l) => l.id === selectedLocationId) || locations[0] || null;
  const backendOnline = healthQuery.data?.status === 'ok';

  const handleSelectSearchResult = async (item: (typeof searchResults)[number]) => {
    const saved = await cqApi.createLocation({
      name: item.name,
      country: item.country,
      admin1: item.admin1,
      latitude: item.latitude,
      longitude: item.longitude,
      timezone: item.timezone,
      elevation_m: item.elevation_m,
      external_id: item.external_id,
      is_saved: true,
    });
    await queryClient.invalidateQueries({ queryKey: ['locations'] });
    setSelectedLocationId(saved.id);
    setSearchQuery('');
    setSearchOpen(false);
  };

  return (
    <div className="cq-ambient-bg flex min-h-screen text-cq-text">
      {/* Desktop Sidebar */}
      <aside
        className={`sticky top-0 hidden h-screen shrink-0 flex-col border-r border-slate-700/30 bg-cq-bg2/90 backdrop-blur-xl transition-all duration-200 lg:flex ${
          sidebarCollapsed ? 'w-[74px]' : 'w-64'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-700/30 px-4">
          <ClimaQuestLogo collapsed={sidebarCollapsed} />
          <button
            onClick={toggleSidebar}
            aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="rounded-md p-1 text-cq-muted hover:bg-cq-elevated hover:text-cq-text"
          >
            {sidebarCollapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        <nav className="flex-1 space-y-0.5 overflow-y-auto px-2.5 py-3" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              title={sidebarCollapsed ? label : undefined}
              className={({ isActive }) =>
                `group relative flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-all ${
                  isActive
                    ? 'bg-gradient-to-r from-cq-cyan/20 via-cq-cyan/10 to-transparent text-cq-cyan'
                    : 'text-cq-muted hover:bg-cq-card/80 hover:text-cq-text'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  {isActive && (
                    <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r bg-cq-cyan shadow-[0_0_8px_#28D7F2]" />
                  )}
                  <Icon className="h-4 w-4 shrink-0" />
                  {!sidebarCollapsed && <span className="truncate">{label}</span>}
                </>
              )}
            </NavLink>
          ))}
        </nav>

        {!sidebarCollapsed && (
          <div className="border-t border-slate-700/30 px-4 py-3 space-y-1.5 text-[11px]">
            <div className="flex items-center gap-2 text-cq-text/90">
              {backendOnline ? (
                <span className="cq-live-dot" />
              ) : (
                <span className="h-2 w-2 rounded-full bg-cq-coral" />
              )}
              <span className="font-medium">
                {backendOnline ? 'API Connected' : 'API Offline'}
              </span>
            </div>
            <div className="text-cq-muted">
              Research intelligence platform — not an official warning issuer.
            </div>
          </div>
        )}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 flex w-72 flex-col border-r border-slate-700/30 bg-cq-bg2">
            <div className="flex h-16 items-center justify-between border-b border-slate-700/30 px-4">
              <ClimaQuestLogo />
              <button
                onClick={() => setMobileOpen(false)}
                aria-label="Close menu"
                className="rounded-md p-1 text-cq-muted hover:text-cq-text"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <nav className="flex-1 space-y-0.5 overflow-y-auto px-3 py-3">
              {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === '/'}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium ${
                      isActive
                        ? 'bg-cq-cyan/15 text-cq-cyan border border-cq-cyan/25'
                        : 'text-cq-muted border border-transparent hover:bg-cq-card hover:text-cq-text'
                    }`
                  }
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center gap-3 border-b border-slate-700/30 bg-cq-bg2/85 px-4 backdrop-blur-xl lg:px-6">
          <button
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation menu"
            className="rounded-md p-1.5 text-cq-muted hover:bg-cq-elevated hover:text-cq-text lg:hidden"
          >
            <Menu className="h-5 w-5" />
          </button>

          {/* Global Location Search */}
          <div className="relative flex-1 max-w-md">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-cq-muted" />
            <input
              type="search"
              value={searchQuery}
              onFocus={() => setSearchOpen(true)}
              onBlur={() => setTimeout(() => setSearchOpen(false), 180)}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setSearchOpen(true);
              }}
              placeholder="Search global city, region, or country..."
              aria-label="Search global location"
              className="cq-input w-full pl-9 pr-3"
            />
            {searchOpen && debouncedQuery.length >= 2 && (
              <div className="cq-glass-float absolute left-0 right-0 top-11 z-40 overflow-hidden rounded-xl">
                {searching ? (
                  <div className="px-4 py-3 text-xs text-cq-muted">Searching Open-Meteo geocoding...</div>
                ) : searchResults.length === 0 ? (
                  <div className="px-4 py-3 text-xs text-cq-muted">No locations found for &quot;{debouncedQuery}&quot;.</div>
                ) : (
                  <ul className="divide-y divide-slate-700/30">
                    {searchResults.map((item) => (
                      <li key={`${item.external_id ?? item.name}-${item.latitude}`}>
                        <button
                          type="button"
                          onMouseDown={() => void handleSelectSearchResult(item)}
                          className="flex w-full items-center justify-between px-4 py-2.5 text-left text-sm transition-colors hover:bg-cq-elevated/90"
                        >
                          <div>
                            <div className="font-medium text-cq-text">{item.name}</div>
                            <div className="text-xs text-cq-muted">
                              {[item.admin1, item.country].filter(Boolean).join(', ') || 'Global coordinate'}
                            </div>
                          </div>
                          <span className="font-mono text-[11px] text-cq-cyan">
                            {item.latitude.toFixed(2)}, {item.longitude.toFixed(2)}
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>

          {/* Active Location Selector & Mission Status */}
          <div className="hidden items-center gap-2 sm:flex">
            <div className="hidden lg:flex items-center gap-2 rounded-lg border border-cq-cyan/25 bg-cq-bg/70 px-2.5 py-1.5 font-mono text-[11px] text-cq-cyan">
              <span className={backendOnline ? 'cq-live-dot' : 'h-2 w-2 rounded-full bg-cq-coral'} />
              <span>{backendOnline ? 'MISSION ONLINE' : 'OFFLINE'}</span>
            </div>
            <select
              aria-label="Select active location"
              value={activeLocation?.id ?? ''}
              onChange={(e) => setSelectedLocationId(Number(e.target.value))}
              className="cq-input max-w-[210px]"
            >
              {locations.length === 0 ? (
                <option value="">No saved locations</option>
              ) : (
                locations.map((loc) => (
                  <option key={loc.id} value={loc.id}>
                    {loc.name}
                    {loc.country ? ` (${loc.country})` : ''}
                  </option>
                ))
              )}
            </select>
            <button
              onClick={() => void queryClient.invalidateQueries()}
              title="Refresh all backend data"
              aria-label="Refresh data"
              className="cq-btn-secondary p-2"
            >
              <RefreshCw className="h-4 w-4" />
            </button>
            <button
              onClick={() => navigate('/settings')}
              title="Units & display settings"
              aria-label="Open settings"
              className="cq-btn-secondary p-2"
            >
              <SlidersHorizontal className="h-4 w-4" />
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 lg:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
