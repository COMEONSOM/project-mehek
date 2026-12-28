import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { bootstrapSavedTheme } from "./theme/ThemeProvider";
import "./styles.css";

bootstrapSavedTheme();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
