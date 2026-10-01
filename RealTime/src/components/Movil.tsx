/**
 * El cuerpo del móvil de los reels.
 *
 * Esta página es el marco: Instagram no está aquí, sino en una webview propia
 * que Rust coloca encima, justo en el hueco de la pantalla (ver
 * `src-tauri/src/movil.rs`). Lo que queda a la vista es el borde del teléfono:
 * arriba la barra con los botones, abajo la raya de inicio. Todo el borde
 * arrastra la ventana.
 *
 * **Scroll sin fin.** El feed de reels ya es infinito; lo que añade AUTO es
 * pasar solo al siguiente cuando el que se ve termina. Eso lo hace el ayudante
 * que corre dentro de Instagram (`src-tauri/src/movil_reels.js`); aquí solo
 * está el interruptor. Arranca encendido —es lo que pidió el señor Persus—.
 */
import React, { useCallback, useEffect, useState } from 'react';
import { getCurrentWindow } from '@tauri-apps/api/window';
import * as movil from '../lib/datos/movil';

/** Cada cuánto se le recuerda a la pantalla si AUTO está encendido: si
 *  Instagram recarga, el ayudante nace encendido y olvidaría un «apagado». */
const RECORDAR_MS = 3_000;

const hora = () =>
  new Date().toLocaleTimeString('es-ES', { hour: '2-digit', minute: '2-digit' });

function ventanaActual() {
  try {
    return getCurrentWindow();
  } catch {
    return null;
  }
}

export const Movil: React.FC = () => {
  const [auto, setAuto] = useState(true);

  const [ahora, setAhora] = useState(hora);

  useEffect(() => {
    const decir = () => { movil.auto(auto).catch(() => {}); };
    decir();
    const id = window.setInterval(decir, RECORDAR_MS);
    return () => window.clearInterval(id);
  }, [auto]);

  useEffect(() => {
    const id = window.setInterval(() => setAhora(hora()), 10_000);
    return () => window.clearInterval(id);
  }, []);

  const siguiente = useCallback(() => {
    movil.siguiente().catch(() => {});
  }, []);

  return (
    <div className="movil" data-tauri-drag-region>
      <div className="movil-barra" data-tauri-drag-region>
        <span className="movil-hora" data-tauri-drag-region>{ahora}</span>
        <span className="movil-titulo" data-tauri-drag-region>
          <span className="movil-punto" />REELS
        </span>
        <div className="movil-botones">
          <button
            className={`movil-btn${auto ? ' activo' : ''}`}
            title={auto ? 'Parar el paso solo' : 'Pasar solo al terminar cada reel'}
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
