import { useState, type FormEvent } from "react";

interface Reference {
  id: string;
  date: string;
  evidence: "controlled" | "physical";
  imported?: boolean;
  medium: string;
  reference_m: number;
  measured_m: number;
  error_m: number;
  within_tolerance: boolean;
}

export function SpatialReference({
  profileId,
  size,
}: {
  profileId: string;
  size: number[];
}) {
  const [rows, setRows] = useState<Reference[]>([]);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const endpoint = "/api/spatial/profiles/" + encodeURIComponent(profileId);
  async function load() {
    try {
      const response = await fetch(endpoint + "/reference-checks", {
        signal: AbortSignal.timeout(6500),
      });
      if (!response.ok) throw new Error("Could not load saved checks.");
      setRows(await response.json());
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const pair = (side: string) =>
      ["A", "B"].map((mark) =>
        ["x", "y"].map((axis) => Number(data.get(side + mark + axis))),
      );
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(endpoint + "/reference-check", {
        method: "POST",
        signal: AbortSignal.timeout(10000),
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          reference_m: Number(data.get("length")),
          tolerance_m: Number(data.get("tolerance")),
          left_px: pair("Left"),
          right_px: pair("Right"),
          evidence: data.get("evidence"),
          medium: data.get("medium"),
          note: data.get("note"),
        }),
      });
      const result = await response.json();
      if (!response.ok)
        throw new Error(
          typeof result.detail === "string"
            ? result.detail
            : "Check the supplied reference data.",
        );
      setMessage(
        result.within_tolerance
          ? "Saved within the specified tolerance."
          : "Saved outside the specified tolerance.",
      );
      await load();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }
  return (
    <details
      className="sp-card sp-wizard"
      onToggle={(e) => {
        if (e.currentTarget.open) void load();
      }}
    >
      <summary>Check a known reference length</summary>
      <p>
        Identify the same two endpoints in synchronized original images at{" "}
        {size.join(" × ")} pixels. Use coordinates before display scaling or
        rectification.
      </p>
      <form onSubmit={submit}>
        <div className="sp-form-grid">
          <label>
            Known length (m)
            <input
              name="length"
              type="number"
              min="0.000001"
              max="10000"
              step="any"
              required
            />
          </label>
          <label>
            Allowed error (m)
            <input
              name="tolerance"
              type="number"
              min="0.000001"
              max="1000"
              step="any"
              required
            />
          </label>
          <label>
            Reference origin
            <select name="evidence" required defaultValue="">
              <option disabled value="">
                Select origin
              </option>
              <option value="controlled">Controlled fixture</option>
              <option value="physical">
                Physical reference, operator reported
              </option>
            </select>
          </label>
          <label>
            Reference medium
            <select name="medium" required defaultValue="">
              <option disabled value="">
                Select medium
              </option>
              <option value="air">Air</option>
              <option value="in_situ_water">In situ water</option>
              <option value="aquarium_through_wall">
                Through aquarium wall
              </option>
            </select>
          </label>
          {["Left", "Right"].flatMap((side) =>
            ["A", "B"].flatMap((mark) =>
              ["x", "y"].map((axis, i) => (
                <label key={side + mark + axis}>
                  {side} endpoint {mark} {axis} (px)
                  <input
                    name={side + mark + axis}
                    required
                    type="number"
                    min="0"
                    max={size[i] - 0.000001}
                    step="any"
                  />
                </label>
              )),
            ),
          )}
          <label>
            Reference or frame description
            <input name="note" maxLength={300} required />
          </label>
        </div>
        <button type="submit" disabled={busy}>
          Save reference check
        </button>
      </form>
      <span role="status">{message}</span>
      {rows.length > 0 && (
        <ul>
          {rows
            .slice(-5)
            .reverse()
            .map((r) => (
              <li key={r.id}>
                {r.imported ? "Imported · " : ""}
                {r.evidence === "physical"
                  ? "Operator-reported physical reference"
                  : "Controlled fixture"}{" "}
                · {r.measured_m.toFixed(4)} m measured ·{" "}
                {r.reference_m.toFixed(4)} m reference · {r.error_m.toFixed(4)}{" "}
                m error ·{" "}
                {r.within_tolerance ? "Within tolerance" : "Outside tolerance"}
              </li>
            ))}
        </ul>
      )}
    </details>
  );
}
