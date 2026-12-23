# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Languages of the interface. The texts in the code are in English; here is their translation."""

from __future__ import annotations

import functools
import re

ES = {
    # Menus
    "&File": "&Archivo", "Open video or sequence…": "Abrir video o secuencia…",
    "Open matte…": "Abrir matte…", "Open existing Z…": "Abrir un Z existente…",
    "Reset shot settings": "Restablecer los ajustes del plano", "Quit": "Salir",
    "&View": "&Ver", "Fit to window": "Ajustar a la ventana", "Dark theme": "Tema oscuro",
    "Language": "Idioma", "&Help": "A&yuda", "Shortcuts and controls": "Atajos y controles",
    # Viewer
    "Drop a video or a sequence here, or use File > Open":
        "Suelta aquí un video o una secuencia, o usa Archivo > Abrir",
    "Previous frame (←)": "Frame anterior (←)", "Play (space)": "Reproducir (espacio)",
    "Next frame (→)": "Frame siguiente (→)", "Range start (I)": "Inicio del rango (I)",
    "Range end (O)": "Fin del rango (O)", "All": "Todo", "Process the whole clip": "Procesar el clip completo",
    "Points": "Puntos", "False color": "Falso color", "Mix 50%": "Mezcla 50%", "View:": "Vista:",
    "Opening…": "Abriendo…", "Opening {name}…": "Abriendo {name}…", "Loading frame…": "Cargando frame…",
    "Loading viewer:": "Cargando el visor:", "Could not open": "No se pudo abrir",
    "Could not open the shot": "No se pudo abrir el plano",
    # Bottom
    "<b>Measured distances</b>": "<b>Distancias medidas</b>", "Delete all": "Borrar todas",
    "Delete": "Borrar", "Meters": "Metros", "Console": "Consola", "Queue": "Cola",
    # Depth
    "Depth": "Profundidad", "Input": "Entrada", "No shot": "Sin plano", "Colorspace": "Espacio de color",
    "auto: EXR linear, others sRGB. Type to search OCIO":
        "auto: EXR lineal, los demás sRGB. Escribe para buscar en OCIO",
    "Exposure": "Exposición", "Only changes what the model and the viewer see":
        "Solo cambia lo que ven el modelo y el visor",
    "First frame": "Primer frame", "Number of a video's first frame": "Número del primer frame de un video",
    "Allow missing frames": "Permitir frames faltantes", "Z channel": "Canal Z", "Mode": "Modo",
    "Relative (0-1, 1 = near)": "Relativo (0-1, 1 = cerca)", "Metric (Z in meters)": "Métrico (Z en metros)",
    "Inverse (1/Z, in 1/m)": "Inverso (1/Z, en 1/m)", "Invert (0 = near)": "Invertir (0 = cerca)",
    "Max. distance": "Distancia máx.", "Cuts": "Cortes", "Detect": "Detectar", "Single shot": "Un solo plano",
    "Shots": "Planos", "Add current frame": "Añadir el frame actual", "Quality": "Calidad",
    "Refine edges using RGB": "Refinar bordes con el RGB", "Resolution": "Resolución",
    "Short side for the model. Higher: more detail, VRAM and time":
        "Lado corto para el modelo. Más alto: más detalle, VRAM y tiempo",
    # Camera
    "Camera": "Cámara",
    "Only used in metric and inverse modes. The focal length or a measured distance is required; with "
    "both, the result is more accurate.":
        "Solo se usa en los modos métrico e inverso. Hace falta la focal o una distancia medida; con las "
        "dos, el resultado es más preciso.",
    "Lens": "Óptica", "Unknown": "Desconocida", "Focal length in mm": "Focal en mm",
    "Focal length in pixels": "Focal en píxeles", "Horizontal FOV": "FOV horizontal", "Type": "Tipo",
    "Value": "Valor", "Sensor width": "Ancho del sensor", "Add measured distance": "Añadir distancia medida",
    "Distance": "Distancia", "Left click in the viewer: adds a point at this distance from the camera.":
        "Clic izquierdo en el visor: añade un punto a esta distancia de la cámara.",
    # Matte
    "Subject matte": "Matte del sujeto", "None": "Ninguno", "File": "Archivo", "Channel": "Canal",
    "Offset": "Desfase", "Matte frame minus plate frame": "Frame del matte menos frame del plano",
    "Remove matte": "Quitar matte",
    "Defines the subject's edge in the Z. Shown in red in the viewer: check that it matches on a frame "
    "with motion.":
        "Define el borde del sujeto en el Z. Se ve en rojo en el visor: comprueba que coincida en un "
        "frame con movimiento.",
    "Choose file": "Elegir archivo", "Choose exr": "Elegir EXR",
    # Output
    "Output": "Salida", "Include original channels": "Incluir los canales originales",
    "RGB, metadata and Z in a single EXR": "RGB, metadatos y Z en un solo EXR", "16-bit Z": "Z de 16 bits",
    "Much smaller files, with less precision in distant Z":
        "Archivos mucho más pequeños, con menos precisión en el Z lejano",
    "Create review MP4": "Crear MP4 de revisión", "Overwrite existing EXRs": "Sobrescribir los EXR existentes",
    "Open output folder": "Abrir la carpeta de salida",
    # Running
    "Generate Z": "Generar Z", "Cancel": "Cancelar", "Add to queue": "Añadir a la cola",
    "With the current settings. The queue is in the tab at the bottom":
        "Con los ajustes actuales. La cola está en la pestaña de abajo",
    "Ready": "Listo", "Starting…": "Iniciando…", "Cancelling…": "Cancelando…", "Reading": "Lectura",
    "Writing": "Escritura", "Finished": "Terminado", "Cancelled": "Cancelado", "Error": "Hubo un error",
    "Did not start": "No arrancó",
    # Queue
    "Add": "Añadir", "Selection": "Selección", "Options": "Opciones", "Start queue": "Iniciar cola",
    "Stop here": "Detener aquí", "Pause": "Pausar", "Resume": "Reanudar",
    "Take no new shots, on any computer. Those running finish":
        "No tomar planos nuevos en ningún equipo. Los que están en marcha terminan",
    "Current shot": "Plano actual", "Files…": "Archivos…", "Folder and subfolders…": "Carpeta y subcarpetas…",
    "Move to the top": "Mover al principio", "Move up": "Subir", "Move down": "Bajar",
    "Move to the bottom": "Mover al final", "Retry": "Reintentar", "Cancel shot": "Cancelar plano",
    "Remove from the queue": "Quitar de la cola", "Apply the current settings": "Aplicar los ajustes actuales",
    "Open in the viewer": "Abrir en el visor", "Show messages": "Ver mensajes",
    "Retry the failed ones": "Reintentar los fallidos", "Remove the finished ones": "Quitar los terminados",
    "Use a shared queue…": "Usar una cola compartida…", "Use my private queue": "Usar mi cola privada",
    "Shot": "Plano", "State": "Estado", "Progress": "Progreso", "Where": "Dónde", "Waiting": "En espera",
    "Processing": "Procesando", "Done": "Hecho", "Failed": "Falló", "PAUSED": "EN PAUSA",
    "Empty queue: add shots with their current settings": "Cola vacía: añade planos con sus ajustes actuales",
    "{done} of {all} done · {failed} failed · {percent}%": "{done} de {all} hechos · {failed} fallidos · {percent}%",
    "Added to the queue: {n}": "Añadidos a la cola: {n}", "No messages yet": "Aún no hay mensajes",
    "Queue folder: {folder}": "Carpeta de la cola: {folder}",
    # Dialogs and notices
    "Add videos or one frame of each sequence": "Añade videos o un frame de cada secuencia",
    "Add every shot of a folder": "Añadir todos los planos de una carpeta",
    "Folder of the shared queue": "Carpeta de la cola compartida",
    "Supported ({globs});;All (*)": "Compatibles ({globs});;Todos (*)",
    "Open a video or one frame of the sequence": "Abrir un video o un frame de la secuencia",
    "Open one frame of the matte": "Abrir un frame del matte", "Open one frame of the Z": "Abrir un frame del Z",
    "Save Z as": "Guardar el Z como",
    "Reloading the shot with the changes. Click again": "Recargando el plano con los cambios. Vuelve a pulsar",
    "Measured distances need metric or inverse mode": "Las distancias medidas necesitan el modo métrico o inverso",
    "The distance must be a number greater than 0": "La distancia debe ser un número mayor que 0",
    "Wheel: zoom\nMiddle button: pan\nF: fit\nLeft click: add measured distance (metric or inverse)\n"
    "Drag the orange line: wipe\n\nSpace: play\n← →: frame by frame\nHome / End: first or last frame\n"
    "I / O: range to process\n1-4: view":
        "Rueda: zoom\nBotón central: desplazar\nF: ajustar\nClic izquierdo: añadir distancia medida (métrico o "
        "inverso)\nArrastrar la línea naranja: wipe\n\nEspacio: reproducir\n← →: frame a frame\nInicio / Fin: "
        "primer o último frame\nI / O: rango a procesar\n1-4: vista",
}

# Errors of the engine, where {} is any text. The console and the terminal keep them in English.
ERRORS = {
    "A process is running. Wait for it to finish or cancel it": "Hay un proceso en marcha. Espera a que termine o cancélalo",
    "Open the shot first": "Abre antes el plano",
    "The output folder does not exist yet": "La carpeta de salida aún no existe",
    "Could not start zgen": "No se pudo iniciar zgen",
    "zgen exited with code {}. See the console": "zgen terminó con el código {}. Mira la consola",
    "zgen exited with code {}": "zgen terminó con el código {}",
    "zgen ended unexpectedly (code {}). {}": "zgen terminó de forma inesperada (código {}). {}",
    "The queue is running. Stop it first": "La cola está en marcha. Detenla antes",
    "Choose at least one GPU in Options": "Elige al menos una GPU en Opciones",
    "No videos or sequences found": "No se encontraron videos ni secuencias",
    "The Z and the plate share no frame numbers": "El Z y el plano no comparten ningún número de frame",
    "The output file is missing": "Falta el archivo de salida",
    "Manual cuts: enter at least one frame": "Cortes manuales: indica al menos un frame",
    "Metric and inverse modes need the focal length or a measured distance. Set it in the Camera tab":
        "Los modos métrico e inverso necesitan la focal o una distancia medida. Indícala en la pestaña Cámara",
    "Could not read the queue: {}": "No se pudo leer la cola: {}",
    "Could not write to the queue: {}": "No se pudo escribir en la cola: {}",
    "There is no shot '{}' in the queue": "No hay ningún plano '{}' en la cola",
    "{}: it would write the same files as '{}', already in the queue":
        "{}: escribiría los mismos archivos que '{}', que ya está en la cola",
    "{} is running: cancel it first": "{} está en marcha: cancélalo antes",
    "{} is running": "{} está en marcha",
    "The process or the computer died {} times with this shot":
        "El proceso o el equipo se cayó {} veces con este plano",
    "The pattern needs #### or %04d: {}": "El patrón necesita #### o %04d: {}",
    "Duplicate frame {}: {} and {}": "Frame {} duplicado: {} y {}",
    "Could not read {}: {}": "No se pudo leer {}: {}",
    "The video ended earlier than expected (frame {})": "El video terminó antes de lo esperado (frame {})",
    "{} is {} and the others are {}": "{} mide {} y los demás {}",
    "{} has no channel '{}'": "{} no tiene el canal '{}'",
    "{} has no Z channel": "{} no tiene canal Z",
    "No mattes match {}": "Ningún matte coincide con {}",
    "The matte is missing frames {} (it has {}). Check --start-frame or --matte-offset.":
        "Al matte le faltan los frames {} (tiene {}). Revisa el primer frame o el desfase del matte.",
    "The matte is {} and the plate {}: the aspect ratio does not match":
        "El matte mide {} y el plano {}: la proporción no coincide",
    "No matte channel has any content. Set --matte-channel":
        "Ningún canal del matte tiene contenido. Indica el canal",
    "Colorspace '{}': {}": "Espacio de color '{}': {}",
    "The OCIO config set in $OCIO does not exist: {}": "La configuración indicada en $OCIO no existe: {}",
    "Unknown colorspace: '{}'. See 'zgen --list-colorspaces'": "Espacio de color desconocido: '{}'",
    "The video starts at frame {}. Check the range": "El video empieza en el frame {}. Revisa el rango",
    "The range does not overlap frames {}": "El rango no coincide con los frames {}",
    "No images match {}": "Ninguna imagen coincide con {}",
    "Missing {} frames: {}. Use --allow-missing to process the existing ones.":
        "Faltan {} frames: {}. Activa «Permitir frames faltantes» para procesar los que hay.",
    "The path is not valid UTF-8, rename it: {}": "La ruta no es UTF-8 válido, renómbrala: {}",
    "{} must contain a single sequence. Found: {}": "{} debe contener una sola secuencia. Se encontró: {}",
    "Folder does not exist: {}": "La carpeta no existe: {}", "Does not exist: {}": "No existe: {}",
    "Unsupported format: {}": "Formato no compatible: {}", "Not installed: {}": "No instalado: {}",
    "ffprobe found no video in {}: {}": "ffprobe no encontró video en {}: {}",
    "Could not decode any frame of {}": "No se pudo decodificar ningún frame de {}",
    "Not enough valid pixels to estimate the metric scale":
        "No hay suficientes píxeles válidos para estimar la escala métrica",
    "The metric fit is inconsistent (negative scale) in this shot":
        "El ajuste métrico es incoherente (escala negativa) en este plano",
    "Could not download the model {}. Internet access is needed the first time ({})":
        "No se pudo descargar el modelo {}. La primera vez hace falta internet ({})",
    "Could not create the cache ({} GB) in {}: {}": "No se pudo crear la caché ({} GB) en {}: {}",
    "Another zgen is already processing this footage to that output":
        "Otro zgen ya está procesando este material hacia esa salida",
    "Could not write {}: {}": "No se pudo escribir {}: {}",
    "--with-rgb: {} {}. Generate the Z separately": "Incluir los canales originales: {} ({}). Genera el Z aparte",
    "--cuts expects comma-separated frames of the clip: {}": "Los cortes deben ser frames del clip separados por comas: {}",
    "The output must be an EXR pattern, e.g. {}": "La salida debe ser un patrón EXR, p. ej. {}",
    "--mode {} needs the focal length (--focal-mm with --sensor-mm, --hfov or --focal-px) or a measured "
    "distance (--ref-distance)": "El modo {} necesita la focal o una distancia medida",
    "--ref-distance only applies to --mode metric or inverse":
        "Las distancias medidas solo se usan en los modos métrico e inverso",
    "--matte is not compatible with --no-refine": "El matte necesita «Refinar bordes con el RGB»",
    "--ref-distance: frame {} is not in the processed range":
        "Distancia medida: el frame {} no está en el rango procesado",
    "--ref-distance: {} is outside the image": "Distancia medida: {} está fuera de la imagen",
    "--ref-distance: point {} falls on sky or infinity": "Distancia medida: el punto {} cae en cielo o infinito",
    "--invert only applies to --mode relative": "Invertir solo se usa en el modo relativo",
    "--half cannot store more than {} m: lower --max-distance":
        "El Z de 16 bits no puede guardar más de {} m: baja la distancia máxima",
    "No supported GPU available. Use --device cpu (much slower)": "No hay ninguna GPU compatible disponible",
    "No {} GPU available. Use --device cpu (much slower)": "No hay ninguna GPU {} disponible",
    "The output would overwrite the input footage": "La salida sobrescribiría el material de entrada",
    "--preview must be a video, e.g. {}": "La revisión debe ser un video, p. ej. {}",
    "--preview would overwrite the input footage": "La revisión sobrescribiría el material de entrada",
    "{} already exists and belongs to another run. Use --overwrite or change -o":
        "{} ya existe y es de otro proceso. Activa «Sobrescribir los EXR existentes» o cambia la salida",
    "Not enough disk space in {}: about {} GB are needed and {} GB are free":
        "No hay espacio suficiente en {}: hacen falta unos {} GB y quedan {} GB",
    "Shot at index {}: {}": "Plano en el índice {}: {}",
    "Without focal length every shot needs its own --ref-distance, and there are {} shots":
        "Sin focal, cada plano necesita su propia distancia medida, y hay {} planos",
    "Non-finite values in frame {}": "Valores no finitos en el frame {}",
    "ffmpeg could not write {}": "ffmpeg no pudo escribir {}",
    "The GPU ran out of memory. Close other programs that use it and run the same command again to resume, "
    "or use a smaller --size":
        "La GPU se quedó sin memoria. Cierra otros programas que la usen y vuelve a generar para continuar, "
        "o baja la resolución",
    "Metric scale {}": "Escala métrica {}", "Reading {}": "Lectura {}", "Depth {}": "Profundidad {}",
    "Writing {}": "Escritura {}", "Starting": "Iniciando",
}

EN = {v: k for k, v in ES.items()}
_language = "en"


def set_language(code: str) -> str:
    global _language
    _language = "es" if code == "es" else "en"
    return _language


def system_language() -> str:
    from PySide6.QtCore import QLocale

    return "es" if QLocale.system().language() == QLocale.Language.Spanish else "en"


def tr(text: str) -> str:
    """The text in the current language, whichever of the two it comes in."""
    english = EN.get(text, text)
    return ES.get(english, english) if _language == "es" else english


@functools.lru_cache(1)
def _patterns() -> list:
    def order(item):  # the most specific first
        return -len(item[0].replace("{}", ""))

    return [
        (re.compile(re.escape(en).replace(r"\{\}", "(.*?)") + r"\Z", re.S), es)
        for en, es in sorted(ERRORS.items(), key=order)
    ]


def tr_error(text: str) -> str:
    if _language != "es":
        return text
    for pattern, es in _patterns():
        if m := pattern.match(text):
            # What is inside may be another message, e.g. "Shot at index 0: ..."
            parts = [tr_error(g) if g and g != text else g for g in m.groups()]
            return es.format(*parts)
    return text


def retranslate(root) -> None:
    """Changes to the current language every fixed text of a window."""
    from PySide6 import QtGui, QtWidgets as W

    def swap(get, put):
        old = get()
        if old and (new := tr(old)) != old:
            put(new)

    for w in [root, *root.findChildren(W.QWidget)]:
        swap(w.toolTip, w.setToolTip)
        swap(w.accessibleName, w.setAccessibleName)
        if isinstance(w, (W.QLabel, W.QAbstractButton)):
            swap(w.text, w.setText)
        elif isinstance(w, (W.QGroupBox, W.QMenu)):
            swap(w.title, w.setTitle)
        elif isinstance(w, W.QLineEdit):
            swap(w.placeholderText, w.setPlaceholderText)
        elif isinstance(w, W.QProgressBar):
            swap(w.format, w.setFormat)
        elif isinstance(w, W.QComboBox) and not w.isEditable():
            for i in range(w.count()):
                swap(lambda: w.itemText(i), lambda t: w.setItemText(i, t))
        elif isinstance(w, W.QTabWidget):
            for i in range(w.count()):
                swap(lambda: w.tabText(i), lambda t: w.setTabText(i, t))
        elif isinstance(w, W.QTableWidget):
            for i in range(w.columnCount()):
                if item := w.horizontalHeaderItem(i):
                    swap(item.text, item.setText)
    for act in root.findChildren(QtGui.QAction):
        swap(act.text, act.setText)
