import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";
import { initToken } from "./lib/api";

const root = createRoot(document.getElementById("root")!);

if (!initToken()) {
  root.render(
    <div className="h-full grid place-items-center p-8">
      <div className="max-w-md text-center">
        <h1 className="text-lg font-semibold">Open ChurchTranslate from the launcher</h1>
        <p className="text-sm text-muted mt-2 leading-relaxed">
          For security, the operator console needs the link printed when the app starts (it contains a one-time
          access token). Run <code className="font-mono text-fg">churchtranslate serve</code> and use the link it opens.
        </p>
      </div>
    </div>,
  );
} else {
  root.render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
