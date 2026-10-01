//! El móvil de los reels: una ventana con forma de teléfono y Instagram dentro.
//!
//! Encargo del señor Persus (2026-10-01): una ventanita en el modo live que,
//! al pulsarla, abra la maqueta de un móvil con su cuenta de Instagram pasando
//! reels sin fin.
//!
//! Instagram no se deja meter en un iframe (`X-Frame-Options: DENY`), así que
//! el truco de la corteza —página nuestra con la app dentro de un iframe— aquí
//! no sirve. El móvil son **dos ventanas pegadas**:
//!
//!   - `movil`: nuestra página (`index.html`, que al ver la etiqueta pinta
//!     `components/Movil.tsx`). Es el cuerpo del teléfono: barra de arriba,
//!     botones y el borde.
//!   - `movil-pantalla`: Instagram de verdad, sin bordes, colocada justo en el
//!     hueco de la pantalla. Es ventana *propiedad* de la otra, así que Windows
//!     la mantiene siempre encima de ella y la esconde al minimizarla; al
//!     arrastrar el marco, `lib.rs` la mueve detrás (`seguir`). Lleva agente
//!     de usuario de iPhone para que Instagram sirva la web móvil, que es la de
//!     los reels en vertical.
//!
//! Se probó primero con dos webviews dentro de una sola ventana (la API
//! `unstable` de Tauri), y esa función dejaba la webview de la ventana
//! principal más pequeña que la ventana: una raya blanca a la derecha y abajo
//! del modo live. Por eso dos ventanas.
//!
//! La sesión de Instagram la inicia el señor Persus a mano la primera vez y se
//! queda en el perfil de WebView2 de la app, como cualquier cookie. Esta
//! página remota no tiene IPC: las capacidades solo cubren páginas locales.

use tauri::{AppHandle, Manager, PhysicalPosition, WebviewUrl, WebviewWindow};

/// Etiqueta del marco. `main.tsx` la mira para pintarlo.
pub const VENTANA: &str = "movil";
const PANTALLA: &str = "movil-pantalla";

const REELS: &str = "https://www.instagram.com/reels/";

/// iPhone con Safari: con el agente de escritorio Instagram sirve los reels en
/// horizontal con barra lateral, que en una pantalla de móvil no cabe.
const AGENTE_IPHONE: &str = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) \
AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1";

// Medidas en píxeles lógicos. El hueco de la pantalla tiene que coincidir con
// el que dibuja `styles/movil.css` (`--movil-*`): si cambia uno, cambia el otro.
const ANCHO: f64 = 360.0;
const ALTO: f64 = 740.0;
const BORDE_LADO: f64 = 12.0;
const BORDE_ARRIBA: f64 = 44.0;
const BORDE_ABAJO: f64 = 40.0;

/// Un móvil no enseña barra de desplazamiento; WebView2 sí, y se comía el
/// borde derecho de los reels.
const SIN_BARRA_JS: &str = r#"(() => {
  const poner = () => {
    const s = document.createElement('style');
    s.textContent = '::-webkit-scrollbar{display:none!important}*{scrollbar-width:none!important}';
    document.documentElement.appendChild(s);
  };
  if (document.documentElement) poner();
  else document.addEventListener('DOMContentLoaded', poner);
})();"#;

/// Pasa al siguiente reel. Busca el contenedor que de verdad desplaza —el
/// mayor de los que tienen barra— y baja una pantalla; el `scroll-snap` de
/// Instagram hace el resto. Si cambia su maqueta, lo peor que pasa es que no
/// se mueve: no hay nada que romper.
const SIGUIENTE_JS: &str = r#"(() => {
  const raiz = document.scrollingElement || document.documentElement;
  let mejor = null;
  for (const e of [raiz, ...document.querySelectorAll('main, section, div')]) {
    if (e.scrollHeight - e.clientHeight < 200) continue;
    const y = e === raiz ? 'auto' : getComputedStyle(e).overflowY;
    if (y !== 'auto' && y !== 'scroll') continue;
    if (!mejor || e.clientHeight > mejor.clientHeight) mejor = e;
  }
  const c = mejor || raiz;
  c.scrollBy({ top: c.clientHeight, behavior: 'smooth' });
})();"#;

/// Dónde va la pantalla, dada la esquina del marco. En físicos: es lo que dan
/// `outer_position` y el evento `Moved`.
fn sitio_pantalla(marco: PhysicalPosition<i32>, escala: f64) -> PhysicalPosition<i32> {
    PhysicalPosition::new(
        marco.x + (BORDE_LADO * escala).round() as i32,
        marco.y + (BORDE_ARRIBA * escala).round() as i32,
    )
}

/// Abre el móvil, o lo trae delante si ya estaba abierto.
#[tauri::command]
pub async fn ventana_movil(app: AppHandle) -> Result<(), String> {
    if let Some(marco) = app.get_webview_window(VENTANA) {
        let _ = marco.unminimize();
        marco.show().map_err(|e| e.to_string())?;
        marco.set_focus().map_err(|e| e.to_string())?;
        return Ok(());
    }

    let marco = tauri::WebviewWindowBuilder::new(&app, VENTANA, WebviewUrl::App("index.html".into()))
        .title("Reels")
        .inner_size(ANCHO, ALTO)
        .resizable(false)
        .decorations(false)
        // Flota sobre el modo live, que va a pantalla completa: sin esto, el
        // primer clic en la llamada lo mandaría detrás y no habría forma de
        // volver a él sin la barra de tareas.
        .always_on_top(true)
        .center()
        .focused(true)
        .build()
        .map_err(|e| e.to_string())?;

    if let Err(e) = montar_pantalla(&marco) {
        // Un marco sin pantalla es un teléfono vacío: fuera los dos.
        let _ = marco.close();
        return Err(e);
    }
    Ok(())
}

fn montar_pantalla(marco: &WebviewWindow) -> Result<(), String> {
    let escala = marco.scale_factor().map_err(|e| e.to_string())?;
    let esquina = marco.outer_position().map_err(|e| e.to_string())?;
    let sitio = sitio_pantalla(esquina, escala);
    let destino: tauri::Url = REELS.parse().map_err(|e| format!("URL invalida: {e}"))?;

    tauri::WebviewWindowBuilder::new(marco.app_handle(), PANTALLA, WebviewUrl::External(destino))
        .title("Reels")
        .inner_size(ANCHO - 2.0 * BORDE_LADO, ALTO - BORDE_ARRIBA - BORDE_ABAJO)
        .position(sitio.x as f64 / escala, sitio.y as f64 / escala)
        .resizable(false)
        .decorations(false)
        .shadow(false)
        .skip_taskbar(true)
        .always_on_top(true)
        .user_agent(AGENTE_IPHONE)
        .initialization_script(SIN_BARRA_JS)
        .owner(marco)
        .map_err(|e| e.to_string())?
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// El marco se ha movido: la pantalla va detrás. Lo llama `lib.rs` con el
/// evento `Moved` de la ventana `movil`.
pub fn seguir(marco: &tauri::Window, esquina: PhysicalPosition<i32>) {
    if let (Some(pantalla), Ok(escala)) = (marco.app_handle().get_webview_window(PANTALLA), marco.scale_factor()) {
        let _ = pantalla.set_position(sitio_pantalla(esquina, escala));
    }
}

/// El marco se ha cerrado: la pantalla no se queda flotando sola.
pub fn cerrar_pantalla(app: &AppHandle) {
    if let Some(pantalla) = app.get_webview_window(PANTALLA) {
        let _ = pantalla.close();
    }
}

fn pantalla(app: &AppHandle) -> Result<WebviewWindow, String> {
    app.get_webview_window(PANTALLA)
        .ok_or_else(|| "El móvil no está abierto".to_string())
}

/// Baja al siguiente reel. Lo llama el botón del marco y su avance automático.
#[tauri::command]
pub async fn movil_siguiente(app: AppHandle) -> Result<(), String> {
    pantalla(&app)?.eval(SIGUIENTE_JS).map_err(|e| e.to_string())
}

/// Vuelve al principio de los reels, venga de donde venga la pantalla.
#[tauri::command]
pub async fn movil_inicio(app: AppHandle) -> Result<(), String> {
    let destino: tauri::Url = REELS.parse().map_err(|e| format!("URL invalida: {e}"))?;
    pantalla(&app)?.navigate(destino).map_err(|e| e.to_string())
}
