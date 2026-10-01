/**
 * El cuerpo del móvil de los reels.
 *
 * Esta página es el marco: Instagram no está aquí, sino en una webview propia
 * que Rust coloca encima, justo en el hueco de la pantalla (ver
 * `src-tauri/src/movil.rs`). Lo que queda a la vista es el borde del teléfono:
 * arriba la barra con los botones, abajo la raya de inicio. Todo el borde
 * arrastra la ventana.
 *
 * **Scroll sin fin.** El feed de reels ya es infinito; lo que añade el marco
 * es el avance solo: cada `PASO_MS` baja al siguiente reel. Arranca encendido
 * —es lo que pidió el señor Persus— y se para con AUTO.
 */
import React, { useCallback, useEffect, useState } from 'react';
import { getCurrentWindow } from '@tauri-apps/api/window';
import * as movil from '../lib/datos/movil';

/** Lo que dura cada reel antes de pasar al siguiente en modo AUTO. */
const PASO_MS = 15_000;

function ventanaActual() {
  try {
    return getCurrentWindow();
  } catch {
    return null;
  }
}

export const Movil: React.FC = () => {
  const [auto, setAuto] = useState(true);

  useEffect(() => {
    if (!auto) return;
    const id = window.setInterval(() => { movil.siguiente().catch(() => {}); }, PASO_MS);
    return () => window.clearInterval(id);
  }, [auto]);

  const siguiente = useCallback(() => {
    movil.siguiente().catch(() => {});
  }, []);

  return (
    <div className="movil" data-tauri-drag-region>
      <div className="movil-barra" data-tauri-drag-region>
        <span className="movil-punto" />
        <span className="movil-titulo" data-tauri-drag-region>REELS</span>
        <div className="movil-botones">
          <button
            className={`movil-btn${auto ? ' activo' : ''}`}
            title={auto ? 'Parar el avance solo' : `Pasar solo cada ${PASO_MS / 1000} s`}
            onClick={() => setAuto(a => !a)}
          >
            AUTO
          </button>
          <button className="movil-btn" title="Siguiente reel" onClick={siguiente}>↓</button>
          <button className="movil-btn" title="Volver al principio" onClick={() => movil.inicio().catch(() => {})}>⌂</button>
          <button className="movil-btn" title="Cerrar" onClick={() => ventanaActual()?.close().catch(() => {})}>✕</button>
        </div>
      </div>

      {/* El hueco: lo tapa la webview de Instagram. Si se ve, es que aún carga. */}
      <div className="movil-pantalla">
        <span>Cargando Instagram…</span>
      </div>

      <div className="movil-pie" data-tauri-drag-region>
        <span className="movil-raya" data-tauri-drag-region />
      </div>
    </div>
  );
};
