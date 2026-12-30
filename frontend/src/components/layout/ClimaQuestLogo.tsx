export function ClimaQuestLogo({ collapsed = false }: { collapsed?: boolean }) {
  return (
    <div className="flex items-center gap-2.5">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-cq-cyan/35 bg-cq-elevated">
        <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" aria-hidden="true">
          <circle cx="12" cy="12" r="8.5" stroke="#27C5E8" strokeWidth="1.6" strokeOpacity="0.65" />
          <path
            d="M4.5 14.2c2.2-1.8 4.4-1.8 6.6 0s4.4 1.8 6.6 0c.6-.5 1.2-.8 1.8-.9"
            stroke="#20D6B0"
            strokeWidth="1.8"
            strokeLinecap="round"
          />
          <circle cx="12" cy="8.5" r="2.2" fill="#27C5E8" />
        </svg>
      </div>
      {!collapsed && (
        <div className="min-w-0 leading-tight">
          <div className="truncate text-sm font-bold tracking-tight text-cq-text">
            ClimaQuest <span className="text-cq-cyan">AI</span>
          </div>
          <div className="truncate text-[10px] font-medium uppercase tracking-widest text-cq-muted">
            Weather Intelligence
          </div>
        </div>
      )}
    </div>
  );
}
