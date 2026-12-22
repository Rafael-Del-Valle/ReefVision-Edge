import { useState } from "react";
import { request } from "../api";

type Boundary = {
  last_confirmed_utc: number;
  restart_seen_utc: number;
  unobserved_seconds: number | null;
  runs_at_last_confirmation: string[];
};

export function ApplianceOutages() {
  const [items, setItems] = useState<Boundary[] | null>(null);
  const [error, setError] = useState("");
  async function refresh() {
    try {
      setItems(await request<Boundary[]>("/api/automation/outages?limit=10"));
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }
  return (
    <details>
      <summary>Service interruptions</summary>
      <button onClick={() => void refresh()}>Read recent interruptions</button>
      {error && <p role="alert">{error}</p>}
      {items?.length === 0 && <p>No unclean service restarts recorded.</p>}
      {items && items.length > 0 && <>
        <p>Each interval starts at the last durable heartbeat and ends when the next service starts. The exact failure time and cause are unknown.</p>
        <ul>{items.map(row => <li key={row.restart_seen_utc}>
          {new Date(row.last_confirmed_utc * 1000).toISOString()} — {new Date(row.restart_seen_utc * 1000).toISOString()}
          {row.unobserved_seconds === null ? " · clock moved backward" : ` · ${row.unobserved_seconds.toFixed(1)} s unobserved`}
          {row.runs_at_last_confirmation.length > 0 && ` · ${row.runs_at_last_confirmation.length} active run(s) at last confirmation`}
        </li>)}</ul>
      </>}
    </details>
  );
}
