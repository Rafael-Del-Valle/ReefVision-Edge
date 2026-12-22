export type FaultKind = "render-error" | "window-error" | "unhandled-rejection";
type Fault = { kind: FaultKind; error_type: string };
const types = [
  "Error",
  "TypeError",
  "RangeError",
  "ReferenceError",
  "SyntaxError",
  "DOMException",
];
const key = "reefvision.edge.pending-faults";
let pending: Fault[] = [];
try {
  const saved: unknown = JSON.parse(sessionStorage.getItem(key) ?? "[]");
  if (Array.isArray(saved))
    pending = saved
      .slice(-16)
      .filter(
        (item) =>
          item &&
          ["render-error", "window-error", "unhandled-rejection"].includes(
            item.kind,
          ) &&
          types.includes(item.error_type),
      )
      .map(({ kind, error_type }) => ({ kind, error_type }));
} catch {
  /* Storage may be disabled. */
}

function save() {
  try {
    sessionStorage.setItem(key, JSON.stringify(pending));
  } catch {
    /* Keep memory queue. */
  }
}

let flushing = false;
export async function flushFaults() {
  if (flushing) return;
  flushing = true;
  try {
    while (pending.length) {
      const item = pending[0];
      const response = await fetch("/api/recovery/fault", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(item),
        signal: AbortSignal.timeout(3500),
      });
      if (!response.ok) break;
      pending = pending.filter((fault) => fault !== item);
      save();
    }
  } catch {
    /* Retry when the heartbeat reconnects. */
  } finally {
    flushing = false;
  }
}

export function reportFault(kind: FaultKind, reason: unknown) {
  const type =
    reason instanceof Error && types.includes(reason.name)
      ? reason.name
      : "Error";
  pending = [...pending.slice(-15), { kind, error_type: type }];
  save();
  void flushFaults();
}

export function installFaultReporting() {
  window.addEventListener("error", (event) =>
    reportFault("window-error", event.error),
  );
  window.addEventListener("unhandledrejection", (event) =>
    reportFault("unhandled-rejection", event.reason),
  );
}
