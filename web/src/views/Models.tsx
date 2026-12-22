import { FormEvent, useEffect, useState } from "react";

import { api } from "../api";
import type { ModelImportRecord, ModelRecord, OnnxInspection } from "../types";

type InspectedModel = ModelRecord & {
  task?: string;
  version?: string;
  countable?: boolean;
};

interface ModelsProps {
  models: InspectedModel[];
  onModelRegistered: (model?: ModelRecord) => void | Promise<void>;
}

const pendingStatuses = new Set(["inspecting", "converting"]);

function familyLabel(record: ModelImportRecord): string {
  return record.inspection?.architecture_family === "ultralytics_yolov8"
    ? "Ultralytics YOLOv8 detection"
    : (record.inspection?.architecture_family ?? "Unknown checkpoint");
}

export function Models({ models, onModelRegistered }: ModelsProps) {
  const [checkpoint, setCheckpoint] = useState<File | null>(null);
  const [configuration, setConfiguration] = useState<File | null>(null);
  const [trusted, setTrusted] = useState(false);
  const [record, setRecord] = useState<ModelImportRecord | null>(null);
  const [modelName, setModelName] = useState("");
  const [confidence, setConfidence] = useState(0.25);
  const [iou, setIou] = useState(0.45);
  const [error, setError] = useState<string | null>(null);
  const [registering, setRegistering] = useState(false);
  const [deploymentFile, setDeploymentFile] = useState<File | null>(null);
  const [onnxModel, setOnnxModel] = useState<File | null>(null);
  const [onnxMetadata, setOnnxMetadata] = useState<File | null>(null);
  const [editMetadata, setEditMetadata] = useState(false);
  const [draftMetadata, setDraftMetadata] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [inspection, setInspection] = useState<OnnxInspection | null>(null);
  useEffect(() => {
    setInspection(null);
  }, [onnxModel, onnxMetadata, editMetadata, draftMetadata]);

  const checkOnnx = async () => {
    if (!onnxModel) return;
    setChecking(true);
    setInspection(null);
    setError(null);
    try {
      let sidecar = onnxMetadata ?? undefined;
      if (editMetadata) {
        sidecar = draftMetadata?.trim() ? new File([draftMetadata], "edited.json") : undefined;
      }
      setInspection(await api.inspectOnnx(onnxModel, sidecar));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "ONNX inspection failed.");
    } finally {
      setChecking(false);
    }
  };
  useEffect(() => {
    if (!editMetadata) return;
    let current = true;
    setDraftMetadata(null);
    if (!onnxMetadata) {
      setDraftMetadata("");
    } else if (onnxMetadata.size > 1048576) {
      setError("Choose a metadata file under 1 MiB for the editor.");
    } else {
      void onnxMetadata
        .text()
        .then((text) => {
          if (current) setDraftMetadata(text);
        })
        .catch(() => {
          if (current) setError("The local metadata file could not be read.");
        });
    }
    return () => {
      current = false;
    };
  }, [editMetadata, onnxMetadata]);

  useEffect(() => {
    if (!record || !pendingStatuses.has(record.status)) return;
    let active = true;
    const poll = async () => {
      try {
        const updated = await api.modelImport(record.id);
        if (!active) return;
        setRecord(updated);
        if (updated.status === "completed") await onModelRegistered();
      } catch (reason) {
        if (active)
          setError(
            reason instanceof Error ? reason.message : "Model import failed.",
          );
      }
    };
    const timer = window.setInterval(() => void poll(), 350);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [record?.id, record?.status, onModelRegistered]);

  const inspect = async () => {
    if (!checkpoint || !trusted) return;
    if (
      !window.confirm(
        "Trusted .pt files can load Python objects. Continue only if you trust this checkpoint?",
      )
    )
      return;
    setError(null);
    try {
      const imported = await api.inspectModelImport(
        checkpoint,
        configuration ?? undefined,
      );
      setRecord(imported);
      setModelName(checkpoint.name.replace(/\.pt$/i, ""));
      if (imported.error) setError(imported.error);
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : "Checkpoint inspection failed.",
      );
    }
  };

  const convert = async () => {
    if (!record || !modelName.trim()) return;
    if (
      !window.confirm(
        "Export this checkpoint as static FP32 ONNX with external NMS and register it locally?",
      )
    )
      return;
    setError(null);
    try {
      const updated = await api.convertModelImport(record.id, {
        modelName: modelName.trim(),
        confidenceThreshold: confidence,
        iouThreshold: iou,
      });
      setRecord(updated);
      if (updated.status === "completed") await onModelRegistered();
      if (updated.error) setError(updated.error);
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : "Checkpoint conversion failed.",
      );
    }
  };

  const registerOnnx = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    if (
      !onnxModel?.size ||
      (editMetadata ? !draftMetadata?.trim() : !onnxMetadata?.size)
    ) {
      setError("Choose both an ONNX model and its JSON metadata.");
      return;
    }
    setRegistering(true);
    setError(null);
    try {
      let metadata = onnxMetadata;
      if (editMetadata && draftMetadata !== null) {
        const value: unknown = JSON.parse(draftMetadata);
        if (!value || Array.isArray(value) || typeof value !== "object")
          throw new Error("Metadata must be a JSON object.");
        metadata = new File([draftMetadata], "reviewed-metadata.json", {
          type: "application/json",
        });
      }
      if (!metadata)
        throw new Error("Choose a metadata file or enter its JSON.");
      await onModelRegistered(await api.registerModel(onnxModel, metadata));
      setEditMetadata(false);
      setDraftMetadata(null);
      form.reset();
      setOnnxModel(null);
      setOnnxMetadata(null);
    } catch (reason) {
      setError(
        reason instanceof Error ? reason.message : "ONNX registration failed.",
      );
    } finally {
      setRegistering(false);
    }
  };

  return (
    <section className="view models-view">
      <div className="view-heading">
        <div>
          <p className="eyebrow">Local model registry</p>
          <h2>Models</h2>
          <p>
            Register an Edge-compatible ONNX model or inspect and convert a
            trusted Ultralytics YOLOv8 detection checkpoint locally.
          </p>
        </div>
        <span className="quiet-chip">{models.length} registered</span>
      </div>

      {error ? (
        <p className="inline-alert" role="alert">
          {error}
        </p>
      ) : null}

      <div className="models-grid">
        <article className="panel model-import-card">
          <p className="panel-kicker">Trusted checkpoint</p>
          <h3>Import PyTorch model</h3>
          <p className="card-note">
            Supported now: Ultralytics YOLOv8 detection. Segmentation,
            classification, pose, and unknown checkpoint families are rejected
            with a compatibility error.
          </p>
          <label>
            <span>Trusted PyTorch checkpoint</span>
            <input
              type="file"
              accept=".pt"
              onChange={(event) => {
                setCheckpoint(event.target.files?.[0] ?? null);
                setRecord(null);
                setTrusted(false);
                setError(null);
              }}
            />
          </label>
          <label>
            <span>Optional args.yaml or data.yaml</span>
            <input
              type="file"
              accept=".yaml,.yml"
              onChange={(event) =>
                setConfiguration(event.target.files?.[0] ?? null)
              }
            />
          </label>
          <label className="check-row trust-check">
            <input
              type="checkbox"
              checked={trusted}
              onChange={(event) => setTrusted(event.target.checked)}
            />
            <span>
              I trust this local checkpoint and understand it will be loaded
            </span>
          </label>
          <button
            className="primary"
            disabled={
              !checkpoint || !trusted || record?.status === "inspecting"
            }
            onClick={() => void inspect()}
          >
            {record?.status === "inspecting"
              ? "Inspecting…"
              : "Inspect checkpoint"}
          </button>

          {record?.inspection ? (
            <section className="inspection-card" aria-label="Checkpoint review">
              <div className="inspection-title">
                <div>
                  <span>Detected model</span>
                  <strong>{familyLabel(record)}</strong>
                </div>
                <span className="status-badge" data-state={record.status}>
                  {record.status.replaceAll("_", " ")}
                </span>
              </div>
              <dl>
                <div>
                  <dt>Task</dt>
                  <dd>{record.inspection.task}</dd>
                </div>
                <div>
                  <dt>Model input</dt>
                  <dd>
                    {record.inspection.input_width} ×{" "}
                    {record.inspection.input_height}
                  </dd>
                </div>
                <div>
                  <dt>Classes</dt>
                  <dd>{record.inspection.class_names.length}</dd>
                </div>
              </dl>
              <ol className="class-list">
                {record.inspection.class_names.map((name, index) => (
                  <li key={`${index}-${name}`}>
                    <span>{index}</span>
                    {name}
                  </li>
                ))}
              </ol>
              {record.status === "awaiting_confirmation" ? (
                <div className="conversion-options">
                  <label>
                    <span>Registered model name</span>
                    <input
                      value={modelName}
                      onChange={(event) => setModelName(event.target.value)}
                    />
                  </label>
                  <div className="threshold-grid">
                    <label>
                      <span>Confidence threshold</span>
                      <input
                        type="number"
                        min="0"
                        max="1"
                        step="0.01"
                        value={confidence}
                        onChange={(event) =>
                          setConfidence(event.target.valueAsNumber)
                        }
                      />
                    </label>
                    <label>
                      <span>IoU threshold</span>
                      <input
                        type="number"
                        min="0"
                        max="1"
                        step="0.01"
                        value={iou}
                        onChange={(event) => setIou(event.target.valueAsNumber)}
                      />
                    </label>
                  </div>
                  <button
                    className="primary"
                    disabled={!modelName.trim()}
                    onClick={() => void convert()}
                  >
                    Convert to ONNX
                  </button>
                </div>
              ) : null}
              {record.status === "converting" ? (
                <p className="progress-note">
                  Converting in a separate local process…
                </p>
              ) : null}
              {record.status === "completed" ? (
                <p className="success-note">
                  Conversion complete. The checkpoint and derived ONNX are
                  registered together.
                </p>
              ) : null}
            </section>
          ) : null}
        </article>

        <div className="models-side">
          <article className="panel model-import-card">
            <h3>Import ReefVision deployment</h3>
            <p>
              Use a trusted deployment ZIP. Import verifies file checksums
              and runs an ONNX test frame with your account permissions.
              Choose the registered model in a project to use it.
            </p>
            <form
              onSubmit={async (event) => {
                event.preventDefault();
                if (!deploymentFile) return;
                const form = event.currentTarget;
                setRegistering(true);
                setError(null);
                try {
                  await onModelRegistered(
                    await api.importDeployment(deploymentFile),
                  );
                  setDeploymentFile(null);
                  form.reset();
                } catch (reason) {
                  setError(
                    reason instanceof Error
                      ? reason.message
                      : "Deployment import failed.",
                  );
                } finally {
                  setRegistering(false);
                }
              }}
            >
              <label>
                Deployment ZIP
                <input
                  name="deployment"
                  type="file"
                  accept=".zip"
                  onChange={(event) =>
                    setDeploymentFile(event.target.files?.[0] ?? null)
                  }
                />
              </label>
              <button
                className="secondary"
                disabled={!deploymentFile || registering}
              >
                Register deployment
              </button>
            </form>
          </article>
          <article className="panel model-import-card">
            <p className="panel-kicker">ONNX Runtime</p>
            <h3>Register ONNX directly</h3>
            <p className="card-note">
              Choose a trusted ONNX graph and its metadata JSON. Registration
              checks the input shape, output types and class order, then runs a
              test frame.
            </p>
            <form onSubmit={(event) => void registerOnnx(event)}>
              <label>
                <span>ONNX model</span>
                <input
                  name="onnx-model"
                  disabled={checking || registering}
                  type="file"
                  accept=".onnx"
                  onChange={(event) =>
                    setOnnxModel(event.target.files?.[0] ?? null)
                  }
                />
              </label>
              <label>
                <span>Model metadata</span>
                <input
                  name="onnx-metadata"
                  disabled={checking || registering}
                  type="file"
                  accept=".json"
                  onChange={(event) =>
                    setOnnxMetadata(event.target.files?.[0] ?? null)
                  }
                />
              </label>
              <label className="inline-check">
                <input
                  type="checkbox"
                  checked={editMetadata}
                  disabled={checking || registering}
                  onChange={(event) => setEditMetadata(event.target.checked)}
                />
                Edit a local metadata copy
              </label>
              {editMetadata && (
                <label>
                  <span>Model metadata JSON</span>
                  <textarea
                    rows={12}
                    spellCheck={false}
                    value={draftMetadata ?? ""}
                    disabled={checking || registering || draftMetadata === null}
                    maxLength={1048576}
                    onChange={(event) => setDraftMetadata(event.target.value)}
                  />
                  <small>
                    Review the model name, ordered classes, input dimensions,
                    preprocessing and outputs before registration.
                  </small>
                </label>
              )}
              <button
                className="secondary"
                disabled={!onnxModel || checking || registering || (editMetadata && draftMetadata === null)}
                type="button"
                onClick={() => void checkOnnx()}
              >
                {checking ? "Checking compatibility…" : "Check compatibility"}
              </button>
              {inspection && (
                <section aria-label="ONNX compatibility">
                  <h4>{inspection.ready ? "Ready for CPU registration" : "Compatibility review"}</h4>
                  <p>{inspection.diagnostic}</p>
                  <dl>
                    {inspection.adapter && <>
                      <dt>Declared adapter and task</dt>
                      <dd>{inspection.adapter} · {inspection.tasks.join(", ")}</dd>
                    </>}
                    <dt>Graph inputs</dt>
                    {inspection.inputs.map(n => <dd key={n.name}>
                      {n.name} · {n.type} · {n.shape.map(d => d ?? "?").join(" × ")}
                    </dd>)}
                    <dt>Graph outputs</dt>
                    {inspection.outputs.map(n => <dd key={n.name}>
                      {n.name} · {n.type} · {n.shape.map(d => d ?? "?").join(" × ")}
                    </dd>)}
                    <dt>Installed execution providers</dt>
                    <dd>{inspection.available_providers.join(", ")}</dd>
                  </dl>
                </section>
              )}
              <button
                className="secondary"
                disabled={registering || checking}
                type="submit"
              >
                {registering ? "Validating…" : "Register ONNX"}
              </button>
            </form>
          </article>
          <article className="panel model-list-card">
            <p className="panel-kicker">Available models</p>
            <h3>Registry</h3>
            {models.length ? (
              <ul>
                {models.map((model) => (
                  <li key={model.id}>
                    <div>
                      <strong>
                        {model.name} · v{model.version ?? "1"}
                      </strong>
                      <span>
                        {(model.task ?? "detection").replaceAll("_", " ")}
                      </span>
                      {model.countable === false && (
                        <span>
                          Class-count logging unavailable for this task.
                        </span>
                      )}
                      <details>
                        <summary>Model details</summary>
                        <dl>
                          <dt>Classes in model order</dt>
                          <dd>
                            {Object.entries(model.classes)
                              .sort(([a], [b]) => Number(a) - Number(b))
                              .map(([, name]) => name)
                              .join(", ")}
                          </dd>
                          {model.deployment && (
                            <>
                              <dt>Deployment</dt>
                              <dd>
                                {model.deployment.id} ·{" "}
                                {model.deployment.version}
                              </dd>
                              <dt>Inference profile</dt>
                              <dd>
                                {model.deployment.metadata.tiling.profile}
                              </dd>
                            </>
                          )}
                          {model.anatomy && (
                            <>
                              <dt>ReefPose anatomy</dt>
                              <dd style={{overflowWrap:"anywhere"}}>{model.anatomy.name} · revision {model.anatomy.revision} · {model.anatomy.schema_id}</dd>
                              <dt>Landmarks in model order</dt>
                              <dd style={{overflowWrap:"anywhere"}}>{model.anatomy.landmarks.map((p,i)=>(
                                <div key={p.landmark_id}>{i+1}. {p.name} · {p.landmark_id}</div>
                              ))}</dd>
                              <dt>Skeleton by landmark ID</dt>
                              <dd style={{overflowWrap:"anywhere"}}>{model.anatomy.skeleton.map(e=>e.source_id+" → "+e.target_id).join(", ") || "No edges defined"}</dd>
                              <dt>Inference</dt>
                              <dd>One animal per frame. Local tracks are estimates. Coordinates and distances use source pixels.</dd>
                            </>
                          )}
                          <dt>Registration provider</dt>
                          <dd>{model.provider}</dd>
                          <dt>Model SHA-256</dt>
                          <dd style={{ overflowWrap: "anywhere" }}>
                            {model.model_sha256}
                          </dd>
                          <dt>Confidence threshold</dt>
                          <dd>{model.confidence_threshold}</dd>
                        </dl>
                      </details>
                      <span>
                        {model.source_format === "ultralytics_pt"
                          ? "Converted .pt + ONNX"
                          : "Direct ONNX"}
                      </span>
                    </div>
                    <small>
                      {Object.keys(model.classes).length} classes ·{" "}
                      {model.input_width} × {model.input_height}
                    </small>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="card-note">No models registered yet.</p>
            )}
          </article>
        </div>
      </div>
    </section>
  );
}
