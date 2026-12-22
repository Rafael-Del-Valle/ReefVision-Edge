import { useEffect, useState } from "react";

type Preference = "dark" | "light" | "system";
const key = "reefvision-edge-appearance";

function saved(): Preference {
  try {
    const value = localStorage.getItem(key);
    return value === "light" || value === "system" ? value : "dark";
  } catch {
    return "dark";
  }
}

function renderPreference(preference: Preference): void {
  const light =
    preference === "light" ||
    (preference === "system" &&
      window.matchMedia?.("(prefers-color-scheme: light)").matches);
  document.documentElement.dataset.appearance = light ? "light" : "dark";
}

export function applyAppearance(): void {
  renderPreference(saved());
}

export function Appearance() {
  const [preference, setPreference] = useState<Preference>(saved);
  useEffect(() => {
    const change = () => setPreference(saved());
    window.addEventListener("storage", change);
    return () => window.removeEventListener("storage", change);
  }, []);
  return (
    <section className="field-workspace panel appearance-control">
      <label>
        Workspace appearance
        <select
          value={preference}
          onChange={(e) => {
            const next = e.target.value as Preference;
            try {
              localStorage.setItem(key, next);
            } catch {
              /* Session-only on restricted browsers. */
            }
            setPreference(next);
            renderPreference(next);
          }}
        >
          <option value="dark">Dark</option>
          <option value="light">Light</option>
          <option value="system">Follow system</option>
        </select>
      </label>
    </section>
  );
}
