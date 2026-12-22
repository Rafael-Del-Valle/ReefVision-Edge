import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { applyAppearance } from "./components/Appearance";
import { App } from "./App";
import { RecoveryRoot } from "./RecoveryRoot";
import { installFaultReporting } from "./recovery";
import "./styles/theme.css";
import "./styles/app.css";
import "./styles/recovery.css";

applyAppearance();
window.matchMedia?.("(prefers-color-scheme: light)")?.addEventListener("change", applyAppearance);
window.addEventListener("storage", applyAppearance);
installFaultReporting();
const root = document.getElementById("root");
if (!root) throw new Error("ReefVision-Edge root element was not found.");
createRoot(root).render(
  <StrictMode>
    <RecoveryRoot>
      <App />
    </RecoveryRoot>
  </StrictMode>,
);
