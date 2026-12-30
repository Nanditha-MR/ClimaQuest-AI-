import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import type { PrecipUnit, TempUnit, WindUnit } from '../utils/units';

interface AppState {
  selectedLocationId: number | null;
  sidebarCollapsed: boolean;
  tempUnit: TempUnit;
  windUnit: WindUnit;
  precipUnit: PrecipUnit;
  timeMode: 'local' | 'utc';
  refreshSeconds: number;
  setSelectedLocationId: (id: number | null) => void;
  toggleSidebar: () => void;
  setTempUnit: (unit: TempUnit) => void;
  setWindUnit: (unit: WindUnit) => void;
  setPrecipUnit: (unit: PrecipUnit) => void;
  setTimeMode: (mode: 'local' | 'utc') => void;
  setRefreshSeconds: (seconds: number) => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      selectedLocationId: null,
      sidebarCollapsed: false,
      tempUnit: 'C',
      windUnit: 'kmh',
      precipUnit: 'mm',
      timeMode: 'local',
      refreshSeconds: 300,
      setSelectedLocationId: (id) => set({ selectedLocationId: id }),
      toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
      setTempUnit: (tempUnit) => set({ tempUnit }),
      setWindUnit: (windUnit) => set({ windUnit }),
      setPrecipUnit: (precipUnit) => set({ precipUnit }),
      setTimeMode: (timeMode) => set({ timeMode }),
      setRefreshSeconds: (refreshSeconds) => set({ refreshSeconds }),
    }),
    { name: 'climaquest-ai-preferences' }
  )
);
