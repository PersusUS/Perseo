// El ayudante que Perseo mete en la pantalla del móvil de los reels.
//
// Corre dentro de Instagram (`initialization_script` en movil.rs), en cada
// carga de página. No tiene IPC ni lo necesita: Rust le habla con `eval`
// llamando a `window.__perseoReels`, y él no contesta nada. Lo que hace:
//
//   - Quita la barra de desplazamiento: un móvil no la enseña.
//   - Esconde los carteles de «Abrir app»: en el móvil de Perseo no hay app
//     que abrir, y tapaban medio reel.
//   - AUTO: pasa al siguiente reel cuando el que se ve TERMINA. Instagram los
//     pone en bucle, así que no hay evento `ended`: se nota porque el tiempo
//     vuelve hacia atrás. Si un reel no tiene vídeo (fotos) o no avanza, un
//     tope lo pasa igual, para que el scroll no se quede parado nunca.
//
// Todo va a ciegas sobre una maqueta que Instagram cambia cuando quiere: si
// algo deja de encajar, lo peor que pasa es que no hace nada.
(() => {
  if (window.__perseoReels) return;

  const TOPE_VIDEO_MS = 90_000;
  const TOPE_SIN_VIDEO_MS = 8_000;
  const CARTELES = /^(abrir app|open app|abrir instagram|open instagram|usar la app|use the app)$/i;

  const estilo = () => {
    if (!document.documentElement || document.getElementById('perseo-reels')) return;
    const s = document.createElement('style');
    s.id = 'perseo-reels';
    s.textContent =
      '::-webkit-scrollbar{display:none!important}' +
      '*{scrollbar-width:none!important}' +
      '[data-perseo-oculto]{display:none!important}';
    document.documentElement.appendChild(s);
  };

  // Sube desde el botón hasta la caja fija que lo sostiene (la barra de
  // arriba o el diálogo) y la esconde. Si no hay caja fija, no toca nada:
  // esconder un botón suelto podría llevarse por delante el reel.
  const esconderCarteles = () => {
    for (const b of document.querySelectorAll('a, button, div[role="button"]')) {
      if (!CARTELES.test((b.textContent || '').trim())) continue;
      for (let e = b; e && e !== document.body; e = e.parentElement) {
        const pos = getComputedStyle(e).position;
        if (pos === 'fixed' || pos === 'sticky') {
          e.setAttribute('data-perseo-oculto', '');
          break;
        }
      }
    }
    // Un diálogo escondido deja el cuerpo sin desplazamiento: se devuelve.
    if (document.body && document.body.style.overflow === 'hidden') {
      document.body.style.overflow = '';
    }
  };

  // El contenedor que de verdad desplaza: el mayor de los que tienen barra.
  const contenedor = () => {
    const raiz = document.scrollingElement || document.documentElement;
    let mejor = null;
    for (const e of [raiz, ...document.querySelectorAll('main, section, div')]) {
      if (e.scrollHeight - e.clientHeight < 200) continue;
      const y = e === raiz ? 'auto' : getComputedStyle(e).overflowY;
      if (y !== 'auto' && y !== 'scroll') continue;
      if (!mejor || e.clientHeight > mejor.clientHeight) mejor = e;
    }
    return mejor || raiz;
  };

  // El vídeo que se está viendo: el más cercano al centro de la pantalla.
  const videoActual = () => {
    const centro = innerHeight / 2;
    let mejor = null;
    let distancia = Infinity;
    for (const v of document.querySelectorAll('video')) {
      const r = v.getBoundingClientRect();
      if (r.bottom <= 0 || r.top >= innerHeight || r.height < 50) continue;
      const d = Math.abs(r.top + r.height / 2 - centro);
      if (d < distancia) { distancia = d; mejor = v; }
    }
    return mejor;
  };

  let auto = true;
  let visto = null;       // el vídeo que se sigue
  let ultimo = 0;         // su último currentTime
  let desde = Date.now(); // cuándo empezó a verse lo que se ve

  const siguiente = () => {
    const c = contenedor();
    c.scrollBy({ top: c.clientHeight, behavior: 'smooth' });
    visto = null;
    desde = Date.now();
  };

  const vigilar = () => {
    estilo();
    esconderCarteles();
    if (!auto || document.hidden) return;

    const v = videoActual();
    if (v !== visto) {
      visto = v;
      ultimo = v ? v.currentTime : 0;
      desde = Date.now();
      return;
    }
    const lleva = Date.now() - desde;
    if (!v) {
      if (lleva > TOPE_SIN_VIDEO_MS) siguiente();
      return;
    }
    const t = v.currentTime;
    const dioLaVuelta = t + 0.5 < ultimo && ultimo > 1;
    const termino = v.ended || (v.duration > 0 && t >= v.duration - 0.25 && !v.loop);
    ultimo = t;
    if (dioLaVuelta || termino || lleva > TOPE_VIDEO_MS) siguiente();
  };

  window.__perseoReels = {
    siguiente,
    auto(activo) {
      if (auto === !!activo) return;
      auto = !!activo;
      visto = null;
      desde = Date.now();
    },
  };

  estilo();
  setInterval(vigilar, 400);
})();
