/**
 * El móvil de los reels, fuera de los componentes que lo pintan.
 *
 * La ventana y lo que pasa dentro de Instagram los lleva Rust
 * (`src-tauri/src/movil.rs`): esta cara solo pide abrir, pasar y volver.
 */
import { invoke } from '@tauri-apps/api/core';

/** Abre el móvil, o lo trae delante si ya estaba abierto. */
export function abrir(): Promise<void> {
  return invoke('ventana_movil');
}

/** Baja al siguiente reel. */
export function siguiente(): Promise<void> {
  return invoke('movil_siguiente');
}

/** Enciende o apaga el paso solo al terminar cada reel. */
export function auto(activo: boolean): Promise<void> {
  return invoke('movil_auto', { activo });
}

/** Vuelve al principio de los reels. */
export function inicio(): Promise<void> {
  return invoke('movil_inicio');
}
