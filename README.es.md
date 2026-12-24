# zgenerator

<a href="README.md"><img src="docs/en-off.svg" alt="English" height="32"></a>
<a href="README.es.md"><img src="docs/es-on.svg" alt="Español" height="32"></a>

Genera un canal Z (EXR, float de 32 bits por defecto, canal `Z`) a partir de un video o una secuencia
de imágenes.

El visor web, `zgen-view`, con un plano de imagen real:

![Wipe entre RGB y Z](docs/viewer-es.webp)

## Ejemplos

Original | Z (modo `relative`) | Niebla añadida con el Z:

![Original, Z y niebla](docs/example-fog.webp)

Original | Z | Fondo desenfocado con el Z:

![Original, Z y desenfoque](docs/example-defocus.webp)

La ventana, con la cola en marcha:

![Ventana de zgen-gui](docs/window-es.webp)

Imágenes de [Tears of Steel](https://mango.blender.org), [Sintel](https://durian.blender.org) y
[Big Buck Bunny](https://peach.blender.org), (c) Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), modificadas. La niebla
y el desenfoque solo son ilustrativos: zgenerator genera el Z y el efecto se hace en tu programa de composición.

## Instalación

- Linux o Windows 10/11 (64-bit), con una GPU NVIDIA. Se recomiendan 6 GB de VRAM libre.
- macOS 15 o posterior, con Apple Silicon.

Los paquetes para Windows y macOS están en beta: por favor, [informa](https://github.com/c4p0/zgenerator/issues) de lo
que falle. El plugin OpenFX es para Linux y Windows.

### Paquete Debian

Descarga el `.deb` desde [Releases](https://github.com/c4p0/zgenerator/releases) e instálalo:

```bash
sudo apt install ./zgenerator_0.4.8_amd64.deb
zgen-setup
```

`zgen-setup` descarga PyTorch, CUDA y otras librerías para tu usuario, en
`~/.local/share/zgenerator`: unos 4 GB de descarga y 8 GB en disco. Se ejecuta solo la primera vez
que abres la app. Los paquetes que ya estén en tu caché de [uv](https://docs.astral.sh/uv/) se
reutilizan. El CUDA de tu sistema no se usa ni se modifica: PyTorch necesita sus propias versiones
exactas. Los comandos son `zgen`, `zgen-gui`, `zgen-view` y `zgen-queue`, sin `uv run`.

Para desinstalar: `zgen-setup --remove` y después `sudo apt remove zgenerator`.

### Windows

Descarga `zgenerator_*_windows_x64.exe` de [Releases](https://github.com/c4p0/zgenerator/releases) y ábrelo. Todavía no
está firmado, así que Windows puede mostrar un aviso: pulsa *Más información* y *Ejecutar de todas formas*. No necesita
administrador. La primera vez que abres zgenerator descarga PyTorch y CUDA: unos 4 GB, y 8 GB en disco.

Para desinstalar: *Configuración > Aplicaciones*.

### macOS

Descarga `zgenerator_*_macos_arm64.dmg` de [Releases](https://github.com/c4p0/zgenerator/releases), ábrelo y arrastra
zgenerator a *Aplicaciones*. Todavía no está firmado por Apple, así que la primera vez macOS lo bloquea: ve a
*Ajustes del Sistema > Privacidad y seguridad* y pulsa *Abrir igualmente*. Después abre Terminal y descarga PyTorch.

Los comandos están en `/Applications/zgenerator.app/Contents/Resources/bin`. Para desinstalar, ejecuta
`zgen-setup --remove` desde esa carpeta, que también quita el plugin OpenFX, y borra la app.

### Desde el código fuente

Requiere [uv](https://docs.astral.sh/uv/) y ffmpeg.

```bash
git clone https://github.com/c4p0/zgenerator.git
cd zgenerator
uv sync
```

Los modelos se descargan de Hugging Face en el primer uso.

## Uso

```bash
uv run zgen shot.mov -o out/shot.####.exr --start-frame 1001 --preview out/preview.mp4
uv run zgen "plates/sh010.####.exr" -o out/sh010.####.exr --colorspace acescg
uv run zgen clip.mov -o out/clip.####.exr --frames 51-150 --colorspace "S-Log3 S-Gamut3.Cine"
uv run zgen "plates/sh010.####.exr" -o out/sh010.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9
uv run zgen-view shot.mov "out/shot.####.exr" --start-frame 1001
```

## Modos

- `relative` (por defecto): disparidad normalizada a 0-1 por plano, 1 = cerca. `--invert` la invierte.
- `inverse`: 1/Z en 1/metros, más alto = más cerca.
- `metric`: Z en metros.

`inverse` y `metric` necesitan la focal o una distancia medida.

`relative` es proporcional a 1/Z salvo por un desplazamiento desconocido: no es distancia lineal.
El rango y la escala son constantes dentro de cada plano; no son comparables entre planos.

## Tamaño de los archivos

`--half` escribe el Z en float de 16 bits. Los archivos son mucho más pequeños: un frame 4K pasó de
24.8 a 1.4 MB. El error en modo `relative` es menor que 0.00025. En modo `metric` la precisión baja
con la distancia: pasos de unos 6 cm a 100 m. Por defecto son 32 bits.

## Escala real a partir de una distancia medida

```bash
uv run zgen shot.mov -o out/shot.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9 \
  --ref-distance 1001,1920,1080,3.5
```

`FRAME,X,Y,METROS`: distancia de la cámara a un píxel, con las coordenadas que muestra Nuke (y desde
abajo, a la resolución original). Se puede repetir; con dos o más, zgen indica cuánto coinciden.
También funciona sin la focal: la medida se toma como Z, así que elige un punto cercano al centro.

## Matte del sujeto

```bash
uv run zgen shot.mxf -o out/shot.####.exr --start-frame 0 --matte "mattes/shot.####.exr"
```

El matte define el borde del Z: útil para el pelo y para sujetos oscuros sobre fondo oscuro.
Los números de frame deben coincidir; si no, usa `--matte-offset` (frame del matte menos frame del
clip). Corrige errores del modelo de hasta unos 17 px en 4K. El canal se detecta solo; se puede
indicar con `--matte-channel`.

## Interfaz gráfica

```bash
uv run zgen-gui                  # o bien: uv run zgen-gui "/path/shot.mov"
```

Distribución inspirada en Sammie-Roto 2: visor, línea de tiempo, puntos y consola a la izquierda;
pestañas Profundidad, Cámara, Matte y Salida a la derecha.

1. Suelta el plano en el visor (o Ctrl+O) y elige su espacio de color.
2. Opcional: marca el rango con I / O.
3. Pulsa **Generar Z**. Al terminar se abre el wipe RGB / Z.

- Ver > Idioma cambia entre inglés y español al instante. La primera vez usa el idioma del sistema. El
  visor web tiene su propio botón. La consola y la terminal están en inglés.
- En modo métrico o inverso, un clic en el visor añade una distancia medida.
- El matte se ve en rojo sobre el plano: sirve para comprobar el desfase.
- Al cancelar se conserva lo ya hecho; si vuelves a generar con los mismos ajustes, continúa.
- El visor usa proxies de 1280 px. El valor de Z bajo el cursor es aproximado; el EXR se escribe a la
  resolución original.
- Los ajustes de cada plano se recuerdan: modo, cámara, puntos, rango, matte y salida.
  Archivo > Restablecer los ajustes del plano vuelve a los valores por defecto. *Sobrescribir los EXR
  existentes* nunca se recuerda.
- F1 muestra los atajos.

## Cola de procesamiento

Procesa muchos planos uno tras otro. Si uno falla, queda anotado y los demás continúan.

En `zgen-gui`, la pestaña **Cola** de la parte inferior: *Añadir* toma el plano actual, varios archivos
o una carpeta entera con sus subcarpetas; también puedes soltar varios archivos. Cada plano guarda una
copia de sus ajustes: los que tenía guardados o, si no tiene, los actuales. *Selección* reordena,
reintenta, cancela, quita o aplica los ajustes actuales a varios planos. Al cerrar la ventana el
trabajo se detiene; los planos siguen en la cola.

Desde la terminal:

```bash
uv run zgen-queue add -- shot.mov -o out/shot.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9
uv run zgen-queue scan /shots/day1 --output-dir /shots/z -- --half    # todos los videos y secuencias
uv run zgen-queue run                                                 # procesar
uv run zgen-queue list
uv run zgen-queue retry --failed
```

- Lo que va después de `--` son las opciones habituales de `zgen`. Sin `--output-dir`, cada Z va a una
  carpeta `zgen` junto a su plano.
- Dos planos que escribirían los mismos archivos se rechazan al añadirlos. Los EXR de otro proceso no
  se reemplazan sin `--overwrite`.
- La cola está en disco: tras un cierre o un corte de luz, `run` continúa donde estaba.
- Si un plano no cabe en el disco, la cola se pausa: libera espacio y usa `retry --failed` y `resume`.
- Además: `pause`, `resume`, `cancel`, `remove`, `move` y `log`. Consulta `zgen-queue --help`.

### Varias GPU

`run` las usa todas, un plano por GPU. Para elegir: `--gpus 0,2`, u *Opciones* en la ventana. Un mismo
plano no se reparte entre varias GPU.

### Varios equipos

Comparten una carpeta (NFS, SMB...); no hace falta un servidor. En cada equipo:

```bash
uv run zgen-queue use /mnt/shared/zgen_queue
uv run zgen-queue run --watch
```

- `--watch` espera más planos cuando la cola se vacía.
- Todos deben ver el material y las salidas en la misma ruta. Si no:
  `run --map /mnt/shots=/media/shots`.
- Si un equipo se cae, otro toma su plano al cabo de un minuto y lo continúa.
- Usa la misma versión de zgenerator y el mismo `$OCIO` en todos: si no, otro equipo no puede continuar
  un plano a medias.
- `use` sin carpeta vuelve a tu cola privada.

## Z dentro del EXR original

`--with-rgb` escribe un solo EXR con los canales, los metadatos y la data window del original más `Z`.
Desde video, PNG o DPX guarda el RGB en half con los valores del archivo, sin convertir: asigna el
espacio de color del original al leerlo. No admite EXR multipart ni deep, ni los que tienen canales
enteros o un `Z` propio.

## Desde Nuke

Añade esto a `~/.nuke/init.py` y reinicia Nuke:

```python
nuke.pluginAddPath("/path/to/zgenerator/nuke")  # .deb: "/usr/lib/zgenerator/nuke"
```

- Windows: `C:/Users/TÚ/AppData/Local/Programs/zgenerator/nuke`
- macOS: `/Applications/zgenerator.app/Contents/Resources/nuke`

1. Selecciona el Read del plano y crea el nodo: Tab > `ZGen` (menú Nodes > zgenerator).
2. Elige el modo y pulsa **Generate Z**. Al cancelar desde la barra de progreso se conserva lo hecho;
   si lo ejecutas de nuevo, continúa.
3. Al terminar crea un Read con el Z, unido al plano con un Copy.

**Send to queue** añade el plano a la [cola](#cola-de-procesamiento) y deja Nuke libre. Con varios
nodos ZGen seleccionados, los envía todos. La cola se procesa desde `zgen-gui` o con
`zgen-queue run`; después, **Load result** crea el Read y el Copy.

- Procesa el archivo del Read, no los nodos intermedios.
- `measured point` y `distance m` equivalen a `--ref-distance`; arrastra el punto en el visor.
- El espacio de color automático de Nuke se ignora. Indícalo a mano en el Read o en el nodo.
- `cuts` está en `none`: cámbialo a `auto` si el clip contiene varios planos.

## Desde Natron y otros hosts OpenFX

Un plugin OpenFX, `ZGenOFX`, genera el Z y lo entrega como imagen. Probado en Natron 2.5 y
2.6, en Nuke 17 y en DaVinci Resolve Studio 21, en Linux. En Nuke es más cómodo el nodo de la sección anterior.

El `.deb` lo instala en `/usr/OFX/Plugins`, y el instalador de Windows, si marcas su casilla, en
`C:\Program Files\Common Files\OFX\Plugins`. En macOS, `zgen-setup --ofx` lo instala en `/Library/OFX/Plugins`.
Desde el código fuente, en Linux, compílalo (requiere g++ y zlib1g-dev) e
indica al host dónde está:

```bash
ofx/build.sh
export OFX_PLUGIN_PATH="$HOME/.local/share/zgenerator/OFX"
```

Para el menú de Natron, añade esto a `~/.Natron/initGui.py`:

```python
import sys
sys.path.append("/path/to/zgenerator/natron")  # .deb: "/usr/lib/zgenerator/natron"
import zgen_natron
zgen_natron.add_menu()
```

1. En Natron, selecciona los Read y usa el menú zgenerator > **ZGen from the selected Reads**. En otros
   hosts, crea el nodo y elige en `File` el video, o un frame de la secuencia.
2. Elige el modo y pulsa **Generate Z**, o **Send to queue** y, cuando termine, **Reload**.
3. El nodo entrega el Z en RGB, o el RGB de la fuente con el Z en alfa (`Show`).

- Procesa el archivo, no los nodos intermedios.
- En proxy no se promedia el Z: eso inventaría profundidades entre el sujeto y el fondo.
- `Frame offset` es para hosts cuyos planos no empiezan en el número de frame del archivo.

### DaVinci Resolve

Probado en DaVinci Resolve Studio 21 para Linux, con videos. Sin probar con secuencias de imágenes, clips con
cambio de velocidad ni proyectos con gestión de color. En Windows y macOS (beta), el plugin está probado
en un host de prueba, aún no en Resolve.

1. Instala el plugin y reinicia Resolve:
   - **Linux:** instala el `.deb` y ejecuta `zgen-setup` si aún no lo has hecho. Si compilaste el plugin desde
     el código fuente, abre Resolve desde la terminal donde definiste `OFX_PLUGIN_PATH`.
   - **Windows:** en el instalador, marca *Plugin OpenFX para DaVinci Resolve*. Pide permiso de administrador.
     Después abre zgenerator una vez, para que descargue lo que necesita. Si ya tienes zgenerator instalado,
     basta con ejecutar `zgen-setup --ofx` en una terminal.
   - **macOS:** usa el Resolve de la web de Blackmagic Design: el de la App Store puede no funcionar con plugins
     de terceros. La primera vez que abres zgenerator, Terminal ofrece instalar el plugin: responde `y`. Si
     zgenerator ya está configurado, y después de cada actualización, ejecuta esto en Terminal:
     `/Applications/zgenerator.app/Contents/Resources/bin/zgen-setup --ofx`
2. Añade `ZGenOFX`, del grupo `zgenerator`:
   - **Edit:** Effects > Open FX. Arrástralo desde Filters al clip, o desde Generators a la timeline.
   - **Color:** Effects. Arrástralo a un nodo.
   - **Fusion:** añade la herramienta `ZGenOFX` y conéctala al clip.
3. En `File`, elige el video original del clip. El plugin no lo toma de la timeline.
4. Pon `Frame offset` en 1, también en clips recortados: con videos, Resolve cuenta desde 0.
5. Elige el modo en `Mode`. Si el clip es un trozo de un video largo, activa `Limit range` y escribe `From` y
   `To`, en frames del video.
6. Pulsa **Generate Z**. Resolve no responde hasta que termina, no muestra el progreso y no se puede cancelar.
   Para planos largos, pulsa **Send to queue**, ejecuta `zgen-queue run` en una terminal y, cuando termine,
   pulsa **Reload**. La pestaña *Cola* de zgenerator también la muestra y la procesa.
7. En `Show`, elige `Z in RGB` para ver el Z, o `Source RGB, Z in alpha` para conservar la imagen.

Los EXR quedan en la carpeta `zgen` junto al video, o donde indique `Z file`, para usarlos en otros programas.

| Problema | Qué revisar |
|---|---|
| `ZGenOFX` no está en la lista | Que hayas reiniciado Resolve y que `ZGen.ofx.bundle` esté en `/usr/OFX/Plugins` (Linux, desde la 0.4.7) o en `C:\Program Files\Common Files\OFX\Plugins` (Windows, desde la 0.5.0b2) o en `/Library/OFX/Plugins` (macOS, desde la 0.5.0b3) |
| Dice que zgenerator no está configurado | Abre zgenerator, o ejecuta `zgen-setup`, y espera a que termine la descarga |
| La imagen sale negra | Falta el Z de ese frame: revisa `Status`, `Limit range` y `Frame offset`. Edit y Color no muestran el error |
| El Z va desfasado un frame | Que `Frame offset` sea 1 |
| Dice que los EXR son de otro proceso | Cambiaste los ajustes: activa `Overwrite` o elige otro `Z file` |

## Comportamiento

- Al ejecutar de nuevo el mismo comando, continúa. Los EXR de otro proceso no se reemplazan sin
  `--overwrite`.
- Los cortes se detectan solos. Si un plano continuo recibe uno falso: `--cuts none`.
- Frames faltantes: se detiene y los enumera. `--allow-missing` sigue con los que hay.
- Los EXR se interpretan como Rec.709 lineal salvo que declaren primarios AP1. Para log o ACES:
  `--colorspace`. El color solo afecta a lo que ve el modelo.
- Caché temporal en `.zgen_cache`, junto a la salida: unos 3.5 MB por frame. Se borra al final.
  El espacio se reserva al principio: si no cabe, te avisa antes de procesar.
- Nunca escribe sobre el video, la secuencia o el matte de entrada, ni siquiera con `--overwrite`.
- El matte debe tener la misma proporción que el plano; su resolución puede ser distinta.
- Una imagen dañada detiene el proceso. Un video con errores de decodificación da un aviso.
- Dos procesos no pueden escribir la misma salida a la vez.

## Rendimiento

RTX 5070 y CPU de 24 hilos, MXF 4K H.264 en S-Log3: 100 frames en 13 s y 423 en 42 s, con
4.1 GB de VRAM y 4.4 GB de RAM. Cada frame 4K ocupa unos 24 MB.

## Limitaciones

- El Z es una estimación. Es menos fiable en pelo, transparencias, reflejos y motion blur.
- La escala métrica puede fallar mucho si no hay objetos de tamaño reconocible: en la escena sintética
  de prueba salió 0.57 veces la real. Con `--ref-distance`, el error medio bajó al 3%.
- El material anamórfico se debe desanamorfizar antes.

## Pruebas

```bash
uv run pytest                                               # sin GPU; también se ejecuta en GitHub
blender -b --factory-startup -P tests/blender/make_gt.py -- /tmp/gt 48
uv run python tests/blender/evaluate.py /tmp/gt             # error frente al Z real, con GPU
```

## Crear el .deb

`packaging/deb/build.sh` empaqueta el último commit en `dist/`. Requiere g++ y zlib1g-dev.

## Licencia

Copyright (C) 2026 Hector Capossiello

zgenerator se distribuye bajo la [GNU AGPL v3](LICENSE) (`AGPL-3.0-only`), sin garantía.

- `ofx/include` es de [OpenFX](https://github.com/AcademySoftwareFoundation/openfx) y conserva su licencia BSD-3-Clause.
- `src/zgenerator/vendor` es código de terceros y conserva su licencia Apache-2.0.
- Los modelos, Video Depth Anything Small y DA3METRIC-LARGE, son Apache-2.0. No están incluidos: se
  descargan en el primer uso.
