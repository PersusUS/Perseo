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
const ALTO: f64 = 760.0;
const BORDE_LADO: f64 = 12.0;
const BORDE_ARRIBA: f64 = 36.0;
const BORDE_ABAJO: f64 = 64.0;
/// Hueco entre el móvil y el canto derecho de la pantalla.
const MARGEN_DERECHO: f64 = 48.0;

/// Lo que se mete en Instagram en cada carga: quita la barra y los carteles
/// de «Abrir app», y lleva el AUTO que pasa de reel al terminar cada uno.
/// Rust le habla con `eval` sobre `window.__perseoReels`. Ver el fichero.
const AYUDANTE_JS: &str = include_str!("movil_reels.js");

/// Sin decodificar vídeo por la gráfica. Medido el 2026-10-04 depurando la
/// pantalla por CDP: con la decodificación D3D11 de serie, el primer reel se
/// quedaba congelado a los ~3 s durante 8-10 s (`DECODER_UNDERFLOW` con 11 s
/// ya descargados), justo cuando Instagram mete otros ocho `<video>` para
/// precargar; luego volvía a pararse. Con el decodificador de software, cero
/// parones y un fotograma perdido en 25 s. Un 720p en H.264 no le cuesta nada
/// a la CPU de este equipo.
const SIN_DECODIFICAR_POR_GPU: &str = "--disable-accelerated-video-decode";

/// Mete `SIN_DECODIFICAR_POR_GPU` en los argumentos de WebView2.
///
/// Va por la variable de entorno y no por `additional_browser_args` de la
/// ventana porque todas las ventanas de la app comparten un mismo navegador:
/// si una pide argumentos distintos de los del navegador ya abierto, WebView2
/// se niega a crearla. La variable vale para todas. A la ventana principal no
/// le afecta: su único vídeo es la cámara, que llega en crudo y no se
/// decodifica. Si la variable ya trae algo (p. ej. un puerto de depuración),
/// se respeta y se añade detrás.
pub fn preparar_webview2() {
    const VARIABLE: &str = "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS";
    let actual = std::env::var(VARIABLE).unwrap_or_default();
    if actual.contains(SIN_DECODIFICAR_POR_GPU) {
        return;
    }
    let nuevo = if actual.trim().is_empty() {
        SIN_DECODIFICAR_POR_GPU.to_string()
    } else {
        format!("{actual} {SIN_DECODIFICAR_POR_GPU}")
    };
    std::env::set_var(VARIABLE, nuevo);
}

/// Dónde va la pantalla, dada la esquina del área de cliente del marco, en
/// físicos. Tiene que ser `inner_position` y no `outer_position`: el marco,
/// aunque no tenga bordes, conserva en Windows uno invisible de 9 px a la
/// izquierda (y 1 px arriba) para la sombra, y contando desde fuera la
/// pantalla quedaba torcida hacia la izquierda, con una franja de marco de
/// 5 px a un lado y de 23 px al otro.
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

    let (x, y) = sitio_marco(&app);
    let marco = tauri::WebviewWindowBuilder::new(&app, VENTANA, WebviewUrl::App("index.html".into()))
        .title("Reels")
        .inner_size(ANCHO, ALTO)
        .resizable(false)
        .decorations(false)
        // Flota sobre el modo live, que va a pantalla completa: sin esto, el
        // primer clic en la llamada lo mandaría detrás y no habría forma de
        // volver a él sin la barra de tareas.
        .always_on_top(true)
        .position(x, y)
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

/// Dónde nace el marco, en lógicos: pegado a la derecha y centrado en alto.
/// Antes nacía en el centro, justo encima de la cara de Perseo, que es lo que
/// oscila al hablar y lo único del modo live que hay que ver siempre. Se mide
/// en el monitor de la ventana principal (si no, en el primario) y en su área
/// de trabajo, para no meterse bajo la barra de tareas.
fn sitio_marco(app: &AppHandle) -> (f64, f64) {
    let monitor = app
        .get_webview_window("main")
        .and_then(|v| v.current_monitor().ok().flatten())
        .or_else(|| app.primary_monitor().ok().flatten());
    let Some(monitor) = monitor else {
        return (0.0, 0.0);
    };
    let escala = monitor.scale_factor();
    let area = monitor.work_area();
    let (izq, arriba) = (area.position.x as f64 / escala, area.position.y as f64 / escala);
    let (ancho, alto) = (area.size.width as f64 / escala, area.size.height as f64 / escala);
    let x = izq + (ancho - ANCHO - MARGEN_DERECHO).max(0.0);
    let y = arriba + ((alto - ALTO) / 2.0).max(0.0);
    (x, y)
}

fn montar_pantalla(marco: &WebviewWindow) -> Result<(), String> {
    let escala = marco.scale_factor().map_err(|e| e.to_string())?;
    let esquina = marco.inner_position().map_err(|e| e.to_string())?;
    let sitio = sitio_pantalla(esquina, escala);
    let destino: tauri::Url = REELS.parse().map_err(|e| format!("URL invalida: {e}"))?;

    let constructor = tauri::WebviewWindowBuilder::new(marco.app_handle(), PANTALLA, WebviewUrl::External(destino))
        .title("Reels")
        .inner_size(ANCHO - 2.0 * BORDE_LADO, ALTO - BORDE_ARRIBA - BORDE_ABAJO)
        .position(sitio.x as f64 / escala, sitio.y as f64 / escala)
        .resizable(false)
        .decorations(false)
        .shadow(false)
        .skip_taskbar(true)
        .always_on_top(true)
        .user_agent(AGENTE_IPHONE)
        .initialization_script(AYUDANTE_JS);
    // `owner` solo existe en Windows (la ventana dueña la arrastra consigo y no
    // sale en la barra). En Linux y macOS lo más parecido es `parent`, que
    // también la mantiene encima del marco.
    #[cfg(windows)]
    let constructor = constructor.owner(marco).map_err(|e| e.to_string())?;
    #[cfg(not(windows))]
    let constructor = constructor.parent(marco).map_err(|e| e.to_string())?;
    constructor.build().map_err(|e| e.to_string())?;
    Ok(())
}

/// El marco se ha movido: la pantalla va detrás. Lo llama `lib.rs` con el
/// evento `Moved` de la ventana `movil`. No usa la posición que trae el
/// evento, que es la de fuera (ver `sitio_pantalla`).
pub fn seguir(marco: &tauri::Window) {
    let pantalla = marco.app_handle().get_webview_window(PANTALLA);
    if let (Some(pantalla), Ok(escala), Ok(esquina)) = (pantalla, marco.scale_factor(), marco.inner_position()) {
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

/// Baja al siguiente reel. Lo llama el botón del marco.
#[tauri::command]
pub async fn movil_siguiente(app: AppHandle) -> Result<(), String> {
    pantalla(&app)?
        .eval("window.__perseoReels && window.__perseoReels.siguiente()")
        .map_err(|e| e.to_string())
}

/// Enciende o apaga el paso automático. El marco lo repite cada pocos
/// segundos: si Instagram recarga la página, el ayudante nace encendido y
/// así vuelve a saber lo que quiere el señor Persus.
#[tauri::command]
pub async fn movil_auto(app: AppHandle, activo: bool) -> Result<(), String> {
    pantalla(&app)?
        .eval(&format!("window.__perseoReels && window.__perseoReels.auto({activo})"))
        .map_err(|e| e.to_string())
}

/// Vuelve al principio de los reels, venga de donde venga la pantalla.
#[tauri::command]
pub async fn movil_inicio(app: AppHandle) -> Result<(), String> {
    let destino: tauri::Url = REELS.parse().map_err(|e| format!("URL invalida: {e}"))?;
    pantalla(&app)?.navigate(destino).map_err(|e| e.to_string())
}
