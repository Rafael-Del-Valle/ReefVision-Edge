import { useEffect, useRef, useState } from "react";
import { field } from "../field";
import type { FieldEvent } from "../field";

export function LocalFieldAlerts({ run }: { run: string }) {
  const [enabled, setEnabled] = useState(false),
    [text, setText] = useState(""),
    [unavailable, setUnavailable] = useState("");
  const audio = useRef<AudioContext | null>(null);
  useEffect(
    () => () => {
      if (audio.current) {
        void audio.current.close().catch(() => {});
        audio.current = null;
      }
    },
    [],
  );
  useEffect(() => {
    if (!enabled) return;
    let active = true,
      timer = 0,
      seen: Set<string> | undefined;
    async function poll() {
      try {
        const rows = await field<FieldEvent[]>(
          "/events?run_id=" + encodeURIComponent(run) + "&limit=100",
        );
        if (!active) return;
        const fresh =
          seen &&
          rows.filter(
            (v) =>
              !seen!.has(v.id) &&
              (v.severity === "warning" || v.severity === "critical"),
          );
        seen = new Set(rows.map((v) => v.id));
        if (fresh?.length) {
          setText(
            fresh.length +
              " new field alert(s). " +
              fresh[0].kind +
              " · " +
              fresh[0].camera,
          );
          const ctx = audio.current;
          if (ctx?.state === "running") {
            const osc = ctx.createOscillator(),
              gain = ctx.createGain();
            gain.gain.setValueAtTime(0.045, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(
              0.001,
              ctx.currentTime + 0.18,
            );
            osc.frequency.value = 660;
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.2);
          }
        }
        setUnavailable("");
      } catch {
        if (active)
          setUnavailable(
            "Local alert check unavailable. The project event log remains available.",
          );
      }
      if (active) timer = window.setTimeout(() => void poll(), 2000);
    }
    void poll();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [run, enabled]);
  return (
    <div>
      <label>
        <input
          type="checkbox"
          checked={enabled}
          onChange={async (e) => {
            const on = e.target.checked;
            if (on) {
              try {
                audio.current ??= new AudioContext();
                await audio.current.resume();
              } catch {
                setText("Audio unavailable. Visual alerts enabled.");
              }
            }
            setEnabled(on);
          }}
        />
        Local visual and audible alerts while this monitor is open
      </label>
      {enabled && (
        <p role="status">
          {unavailable ||
            text ||
            "Watching for new warning and critical events."}
        </p>
      )}
    </div>
  );
}
