import React, { Component, useEffect, useState } from "react";
import { fetchHealth } from "./api/client";
import type { HealthStatus } from "./types/telemetry";
import { KnOTSAlignmentLab } from "./views/KnOTSAlignmentLab";
import { LiveMoLoRAArena } from "./views/LiveMoLoRAArena";
import { RooflineAblationView } from "./views/RooflineAblationView";
import { SubspaceObservatory } from "./views/SubspaceObservatory";

type TabId = "observatory" | "knots" | "arena" | "roofline";

class StudioErrorBoundary extends Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="m-6 rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 text-sm text-rose-200">
          Studio recovered from an error: {this.state.message}
        </div>
      );
    }
    return this.props.children;
  }
}

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>("observatory");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((h) => {
        if (active) setHealth(h);
      })
      .catch(() => {
        // Handled per-view
      });
    return () => {
      active = false;
    };
  }, []);

  const tabs: Array<{ id: TabId; label: string }> = [
    { id: "observatory", label: "1. Subspace Observatory" },
    { id: "knots", label: "2. KnOTS Alignment Lab" },
    { id: "arena", label: "3. Live MoLoRA Arena" },
    { id: "roofline", label: "4. Roofline & Ablation" },
  ];

  const copyQuickstart = () => {
    const cmd = 'uvx "loraspec[spectral]" audit ./lora_a ./lora_b --html card.html';
    void navigator.clipboard?.writeText(cmd);
    setCopiedCmd(true);
    window.setTimeout(() => setCopiedCmd(false), 1600);
  };

  return (
    <div className="min-h-screen text-slate-100 flex flex-col">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070A0F]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-slate-700/80 bg-[#0F1522] p-1.5 shadow-inner">
              <svg
                data-testid="studio-brand-mark"
                viewBox="0 0 64 64"
                className="h-6 w-6"
                fill="none"
                role="img"
                aria-label="loraspec Grassmann mark"
              >
                <polygon points="8,18 30,8 30,42 8,52" fill="#38BDF8" />
                <polygon points="34,22 56,12 56,46 34,56" fill="#10B981" />
                <rect x="29" y="14" width="6" height="36" rx="1.5" fill="#F8FAFC" />
              </svg>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-wide text-slate-100">
                  loraspec Studio
                </h1>
                <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                  Apache-2.0
                </span>
              </div>
              <p className="font-mono text-[11px] text-slate-400">
                LoRA Subspace Auditor (KnOTS) &amp; Top-k MoLoRA Triton Telemetry
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
            <button
              type="button"
              onClick={copyQuickstart}
              title="Copy CPU CLI quickstart command"
              className="hidden sm:inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-[#0F1522] px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-cyan-400/60 hover:text-cyan-200"
            >
              <span className="text-cyan-400">$</span>
              <span>uvx &quot;loraspec[spectral]&quot; audit</span>
              <span className="ml-1 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-emerald-300">
                {copiedCmd ? "Copied!" : "Copy"}
              </span>
            </button>

            <a
              href="https://github.com/sashwat2212/loraspec"
              target="_blank"
              rel="noreferrer"
              className="rounded-lg border border-slate-700/80 bg-[#0F1522] px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-slate-500 hover:text-white"
            >
              GitHub ↗
            </a>

            <span
              data-testid="health-badge"
              className="inline-flex items-center gap-2 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 text-emerald-300"
            >
              <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
              {health
                ? `${health.demo_replay ? "DEMO_REPLAY" : "LIVE_GPU"} | ${health.backend} | v${health.version}`
                : "connecting..."}
            </span>
          </div>
        </div>

        <nav className="mx-auto flex max-w-7xl gap-2 overflow-x-auto px-4 pb-2.5 sm:px-6">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              data-testid={`nav-${tab.id}`}
              onClick={() => setActiveTab(tab.id)}
              className={`rounded-lg border px-3.5 py-1.5 text-xs font-medium whitespace-nowrap transition ${
                activeTab === tab.id
                  ? "border-cyan-400/50 bg-cyan-500/10 text-cyan-200 shadow-[0_0_18px_rgba(56,189,248,0.14)]"
                  : "border-transparent text-slate-400 hover:border-slate-800 hover:bg-slate-800/40 hover:text-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        <StudioErrorBoundary>
          {activeTab === "observatory" && <SubspaceObservatory />}
          {activeTab === "knots" && <KnOTSAlignmentLab />}
          {activeTab === "arena" && <LiveMoLoRAArena />}
          {activeTab === "roofline" && <RooflineAblationView />}
        </StudioErrorBoundary>
      </main>

      <footer className="border-t border-slate-800/70 bg-[#070A0F]/90 py-3">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 font-mono text-[11px] text-slate-500 sm:px-6">
          <span>
            loraspec v1.0.0 · Apache-2.0 · Zero-Pickle .safetensors · Factorized KnOTS · @triton.jit Arrow-SGMV
          </span>
          <span>Zero-GPU Replay Mode Enabled</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
