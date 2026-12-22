# zgenerator

Genera un canal Z (EXR 32-bit float, canal `Z`) desde un video o una secuencia de imágenes.

## Instalación

Linux, GPU NVIDIA con 6 GB de VRAM libres (recomendado), [uv](https://docs.astral.sh/uv/) y ffmpeg.

```bash
git clone https://github.com/c4p0/zgenerator.git
cd zgenerator
uv sync
```

Los modelos se descargan de Hugging Face en el primer uso.

## Uso

```bash
uv run zgen plano.mov -o out/plano.####.exr --start-frame 1001 --preview out/preview.mp4
uv run zgen "plates/sh010.####.exr" -o out/sh010.####.exr --colorspace acescg
uv run zgen clip.mov -o out/clip.####.exr --frames 51-150 --colorspace "S-Log3 S-Gamut3.Cine"
uv run zgen "plates/sh010.####.exr" -o out/sh010.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9
uv run zgen-view plano.mov "out/plano.####.exr" --start-frame 1001
```

## Modos

- `relative` (default): disparidad normalizada 0-1 por plano, 1 = cerca. `--invert` la da vuelta.
- `inverse`: 1/Z en 1/metros, mayor = cerca.
- `metric`: Z en metros. `inverse` y `metric` necesitan la focal.

`relative` es proporcional a 1/Z salvo un offset desconocido: no es distancia lineal.
El rango y la escala son constantes dentro de cada plano; entre planos no son comparables.

## Escala real con una distancia medida

```bash
uv run zgen plano.mov -o out/plano.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9 \
  --ref-distance 1001,1920,1080,3.5
```

`FRAME,X,Y,METROS`: distancia de la cámara a un píxel, con las coordenadas que da Nuke (y desde
abajo, a resolución original). Se puede repetir; con dos o más informa de cuánto concuerdan.
Sin focal también funciona: toma la medida como Z, así que elige un punto cerca del centro.

## Matte del sujeto

```bash
uv run zgen plano.mxf -o out/plano.####.exr --start-frame 0 --matte "mattes/plano.####.exr"
```

El matte define el borde del Z: útil en pelo y en sujetos oscuros sobre fondo oscuro. Los números
de frame deben coincidir. Corrige errores del modelo de hasta unos 17 px en 4K. El canal se detecta solo; se puede fijar con `--matte-channel`.

## Interfaz gráfica

```bash
uv run zgen-gui                  # o: uv run zgen-gui "/ruta/plano.mov"
```

Disposición inspirada en Sammie-Roto 2: visor, slider, puntos y consola a la izquierda; pestañas
Depth, Cámara, Matte y Salida a la derecha.

1. Arrastra el plano al visor (o Ctrl+O) y elige su colorspace.
2. Opcional: marca el rango con I / O.
3. Pulsa **Generar Z**. Al terminar se abre el wipe RGB / Z.

- En modo métrico o inverso, un clic en el visor añade una distancia medida.
- El matte se ve en rojo sobre el plano: sirve para comprobar el offset.
- Cancelar conserva lo hecho; repetir con los mismos ajustes reanuda.
- El visor usa proxies de 1280 px. El valor de Z bajo el cursor es aproximado; el EXR sale a
  resolución original.
- F1 muestra los atajos.

## Z dentro del EXR original

`--with-rgb` escribe un solo EXR con los canales, metadatos y data window del original más `Z`.
Desde video, PNG o DPX guarda RGB en half con los valores del archivo, sin convertir: al leerlo
asigna el colorspace del original. No admite EXR multipart, deep, con canales enteros o que ya
tengan `Z`.

## Desde Nuke

Añade a `~/.nuke/init.py` y reinicia Nuke:

```python
nuke.pluginAddPath("/ruta/a/zgenerator/nuke")
```

1. Selecciona el Read del plano y crea el nodo: Tab > `ZGen` (menú Nodes > zgenerator).
2. Elige modo y pulsa **Generar Z**. Cancelar en la barra conserva lo hecho; repetir reanuda.
3. Al terminar crea un Read con el Z, unido al plano con un Copy.

- Procesa el archivo del Read, no los nodos intermedios.
- `punto medido` y `distancia m` equivalen a `--ref-distance`; el punto se mueve en el visor.
- El colorspace automático de Nuke se ignora. Elígelo a mano en el Read o en el nodo.
- `cortes` está en `none`: ponlo en `auto` si el clip contiene varios planos.

## Comportamiento

- Repetir el mismo comando reanuda. No reemplaza EXR de otro proceso sin `--overwrite`.
- Los cortes se detectan solos. Si el plano es continuo y detecta uno falso: `--cuts none`.
- Faltan frames: se detiene y los lista. `--allow-missing` continúa con los existentes.
- EXR se asume lineal Rec.709 salvo que declare primarios AP1. Para log o ACES: `--colorspace`.
  El color solo afecta a lo que ve el modelo.
- Cache temporal en `.zgen_cache`, junto a la salida: unos 3,5 MB por frame. Se borra al terminar.
  El espacio se reserva al empezar: si no cabe, avisa antes de procesar.
- Nunca escribe sobre el video, la secuencia o el matte de entrada, tampoco con `--overwrite`.
- El matte debe tener la misma proporción que el plano; la resolución puede ser otra.
- Una imagen dañada detiene el proceso. Un video con errores de decodificación da un aviso. Dos procesos no pueden escribir la misma salida a la vez.

## Rendimiento

RTX 5070 y CPU de 24 hilos, MXF H.264 4K en S-Log3: 100 frames en 13 s y 423 en 42 s, con 4,1 GB
de VRAM y 4,4 GB de RAM. Cada frame 4K ocupa unos 24 MB.

## Límites

- Es Z estimado. Falla más en pelo, transparencias, reflejos y motion blur.
- La escala métrica puede desviarse mucho si no hay objetos de tamaño reconocible: en la escena
  sintética de prueba salió 0,57 veces la real. Con `--ref-distance`, el error medio bajó al 3 %.
- El lente anamórfico debe entrar ya desanamorfizado.

## Tests

```bash
uv run pytest                                               # sin GPU
blender -b --factory-startup -P tests/blender/make_gt.py -- /tmp/gt 48
uv run python tests/blender/evaluate.py /tmp/gt             # error contra Z real, con GPU
```

## Licencia

Copyright (C) 2026 Hector Capossiello

zgenerator se distribuye bajo la [GNU AGPL v3](LICENSE) (`AGPL-3.0-only`), sin garantía.

- `src/zgenerator/vendor` es código de terceros y conserva su licencia Apache-2.0.
- Los modelos, Video Depth Anything Small y DA3METRIC-LARGE, son Apache-2.0. No se incluyen: se
  descargan en el primer uso.
