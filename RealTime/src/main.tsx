import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { Corteza } from "./components/Corteza";
import { Movil } from "./components/Movil";
import { getCurrentWindow } from "@tauri-apps/api/window";
import "./styles/globals.css";

/**
 * Esta misma build viste dos casas: la ventana de Perseo (App, la llamada) y
 * las cortezas — las ventanas de proyecto y del grafo, que solo tienen barra
 * e iframe (ver components/Corteza.tsx). Quién es quién lo dice la ETIQUETA
 * de la ventana: `main` es Perseo; `proyecto-*` y `grafo-*` son cortezas. La
 * etiqueta la inyecta Tauri de forma síncrona en páginas locales, así que el
 * reparto no espera a ninguna llamada. Fuera de Tauri (npm run dev en el
 * navegador) no hay etiqueta y se cae al lado de siempre.
 *
 * La tercera casa es `movil`: el cuerpo del teléfono de los reels, con
 * Instagram en otra webview encima (ver src-tauri/src/movil.rs).
 */
function queVentanaSoy(): "corteza" | "movil" | "perseo" {
  try {
    const etiqueta = getCurrentWindow().label;
    if (etiqueta === "movil") return "movil";
    return etiqueta.startsWith("proyecto-") || etiqueta.startsWith("grafo-")
      ? "corteza"
      : "perseo";
  } catch {
    return "perseo";
  }
}

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    {{ corteza: <Corteza />, movil: <Movil />, perseo: <App /> }[queVentanaSoy()]}
  </React.StrictMode>,
);
