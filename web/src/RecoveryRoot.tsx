import { Component, useEffect, useState, type ReactNode } from "react";
import { flushFaults, reportFault } from "./recovery";

class InterfaceBoundary extends Component<
  { children: ReactNode },
  { failed: boolean; attempts: number }
> {
  state = { failed: false, attempts: 0 };
  timer?: number;
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(error: Error) {
    reportFault("render-error", error);
    window.clearTimeout(this.timer);
    if (this.state.attempts < 2) {
      this.timer = window.setTimeout(
        this.retry,
        1500 * (this.state.attempts + 1),
      );
    }
  }
  componentWillUnmount() {
    window.clearTimeout(this.timer);
  }
  retry = () => {
    window.clearTimeout(this.timer);
    this.setState(({ attempts }) => ({
      failed: false,
      attempts: attempts + 1,
    }));
  };
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <main className="startup-shell">
        <section className="startup-card panel" role="alert">
          <h1>Interface recovery</h1>
          <p>
            {this.state.attempts < 2
              ? "Reopening the monitoring interface…"
              : "Automatic retries have paused. You can reopen the interface when ready."}
          </p>
          <p>The monitoring service manages recording independently.</p>
          <button type="button" onClick={this.retry}>
            Reopen interface
          </button>
        </section>
      </main>
    );
  }
}

type Connection = "connecting" | "online" | "offline";
export function RecoveryRoot({ children }: { children: ReactNode }) {
  const [connection, setConnection] = useState<Connection>("connecting");
  const [generation, setGeneration] = useState(0);
  const [desktop, setDesktop] = useState(false);
  const [serviceStatus, setServiceStatus] = useState(
    "Checking monitoring status",
  );
  useEffect(() => {
    let active = true;
    let failures = 0;
    let timer: number;
    let lastInstance = "";
    const controller = new AbortController();
    async function poll() {
      try {
        const response = await fetch("/api/recovery/heartbeat", {
          method: "POST",
          cache: "no-store",
          signal: AbortSignal.any([
            controller.signal,
            AbortSignal.timeout(3500),
          ]),
        });
        if (!response.ok) throw new Error("Service unavailable");
        const data = await response.json();
        if (!active) return;
        if (failures > 0 || (lastInstance && data.instance !== lastInstance))
          setGeneration((v) => v + 1);
        lastInstance = data.instance;
        failures = 0;
        setConnection("online");
        setDesktop(data.desktop === true);
        setServiceStatus(
          data.monitoring_active ? "Monitoring active" : "Monitoring stopped",
        );
        void flushFaults();
      } catch {
        if (!active) return;
        failures += 1;
        setConnection("offline");
        setServiceStatus("Monitoring status unknown");
      }
      if (active)
        timer = window.setTimeout(
          poll,
          Math.min(15000, 2000 * 2 ** Math.min(3, failures)),
        );
    }
    void poll();
    return () => {
      active = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, []);
  return (
    <>
      {connection === "offline" && (
        <div role="status" className="service-warning">
          Service connection interrupted. Reconnecting… Monitoring status
          unknown.
        </div>
      )}
      <InterfaceBoundary key={generation}>{children}</InterfaceBoundary>
      {desktop && (
        <details className="desktop-actions">
          <summary>{serviceStatus} · Desktop</summary>
          <button onClick={() => void desktopAction("close")}>
            Close interface…
          </button>
          <button onClick={() => void desktopAction("shutdown")}>
            Shut down service…
          </button>
        </details>
      )}
    </>
  );
}

async function desktopAction(action: "close" | "shutdown") {
  if (
    action === "shutdown" &&
    !window.confirm(
      "Shut down ReefVision Edge and stop all monitoring and recording?",
    )
  )
    return;
  try {
    const response = await fetch("/api/recovery/desktop-action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    });
    if (!response.ok) throw new Error();
  } catch {
    window.alert(
      "The desktop control could not reach the monitoring service. Use the window close button to see your options.",
    );
  }
}
