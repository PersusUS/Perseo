/**
 * El cuerpo del móvil de los reels.
 *
 * Esta página es el marco: Instagram no está aquí, sino en una webview propia
 * que Rust coloca encima, justo en el hueco de la pantalla (ver
 * `src-tauri/src/movil.rs`). Lo que queda a la vista es el borde del teléfono:
 * arriba la barra de estado, abajo la barbilla con los mandos y la raya de
 * inicio. Todo el borde arrastra la ventana.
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
      {/* Los botones del canto, como los de volumen y encendido: solo dibujo.
          Una ventana no puede sacar nada fuera de su rectángulo, así que van
          por dentro, pegados al borde. */}
      <span className="movil-canto movil-canto-vol" data-tauri-drag-region />
      <span className="movil-canto movil-canto-vol2" data-tauri-drag-region />
      <span className="movil-canto movil-canto-encendido" data-tauri-drag-region />

      {/* Arriba, la barra de estado de un teléfono y nada más: hora, isla y
          cobertura. Los mandos bajan a la barbilla, donde se pulsan con el
          pulgar; arriba competían con la hora y el móvil no parecía un móvil. */}
      <div className="movil-estado" data-tauri-drag-region>
        <span className="movil-hora" data-tauri-drag-region>{ahora}</span>
        <span className="movil-isla" data-tauri-drag-region>
          <span className="movil-isla-camara" />
        </span>
        <span className="movil-cobertura" data-tauri-drag-region>
          <span className="movil-senal"><i /><i /><i /><i /></span>
          <span className="movil-bateria"><i /></span>
        </span>
      </div>

      {/* El hueco: lo tapa la webview de Instagram. Si se ve, es que aún carga. */}
      <div className="movil-pantalla">
        <span>Cargando Instagram…</span>
      </div>

      <div className="movil-barbilla" data-tauri-drag-region>
        <div className="movil-mandos">
          <button
            className={`movil-btn movil-btn-auto${auto ? ' activo' : ''}`}
            title={auto ? 'Parar el paso solo' : 'Pasar solo al terminar cada reel'}
            onClick={() => setAuto(a => !a)}
          >
            <span className="movil-estado-punto" />AUTO
          </button>
          <button className="movil-btn" title="Siguiente reel" onClick={siguiente}>↓</button>
          <button className="movil-btn" title="Volver al principio" onClick={() => movil.inicio().catch(() => {})}>⌂</button>
          <button className="movil-btn" title="Cerrar" onClick={() => ventanaActual()?.close().catch(() => {})}>✕</button>
        </div>
        <span className="movil-raya" data-tauri-drag-region />
      </div>
    </div>
  );
};
