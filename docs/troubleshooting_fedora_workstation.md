# Troubleshooting con Fedora Workstation

Resumen ejecutivo del problema técnico enfrentado en Fedora Workstation y cómo se resolvió estructuradamente.

---

## 📋 Resumen del Problema

El intento de instalar las dependencias de desarrollo de Inteligencia Artificial (`langchain`, `pydantic`, `numpy`, etc.) mediante el comando `pip install -r requirements.txt` fallaba consecutivamente debido a la **incompatibilidad y falta de soporte maduro para Python 3.14** (una versión en desarrollo/experimental).

### Cronología de los errores detectados:

1. **Falta de Compilador C++ (Primer error):** Al no existir binarios precompilados (`wheels`) de `numpy==1.26.4` para Python 3.14, el sistema intentó compilarlo desde su código fuente, fallando inmediatamente porque no tenías instalado un compilador de C++ (`g++`).
2. **Falta de Archivos de Desarrollo de Python (Segundo error):** Tras instalar el compilador, la construcción de `numpy` se detuvo nuevamente por la ausencia del archivo de cabecera `Python.h` (requerido para que C/C++ se comunique con Python), debido a que no tenías instalado el paquete `python-devel` del sistema operativo.
3. **Fallo Crítico con Rust/Cargo (Tercer error):** Tras resolver lo anterior, el instalador colapsó por completo al intentar compilar **`pydantic-core`**. Esta librería requiere el compilador de **Rust (`cargo`)** para construirse desde cero. Al no estar presente en tu sistema y no existir un binario empaquetado para Python 3.14, la instalación se volvió inviable sin montar un entorno de compilación masivo.

---

## 💡 La Solución Aplicada

En lugar de continuar resolviendo una cadena interminable de errores de compilación nativa (C++, C, Rust) para una versión de Python tan prematura, la solución definitiva consistió en un **cambio estratégico hacia un entorno estable**.

### Pasos que resolvieron el problema:

1. **Bajar a una versión de Python madura pero moderna:** Se optó por utilizar **Python 3.13**, la última versión estable lanzada.
2. **Aislamiento en un nuevo Entorno Virtual:** Se eliminó el entorno virtual conflictivo anterior y se generó uno nuevo (`.venv-gemini-3`) gestionado exclusivamente bajo el intérprete de Python 3.13 en Fedora.
3. **Instalación Directa mediante "Wheels" (Binarios):** Al ejecutar `pip install -r requirements.txt` en Python 3.13, el servidor de PyPI (Python Package Index) sí disponía de los binarios ya compilados de forma nativa para tu arquitectura Linux (`manylinux_2_28_x86_64`).

---

## 📈 Resultado Final

* **Instalación 100% Exitosa:** Librerías complejas como `pydantic-core`, `pillow` (gráficos) y `grpcio` se descargaron e instalaron en segundos sin necesidad de compilar una sola línea de código en tu máquina.
* **Entorno Listo:** Tu pipeline de LangChain quedó configurado limpiamente con todas las integraciones comunitarias y los SDKs de Google GenAI y Cohere listos para producción.

---

## Resumen de Comandos Aplicados

- `md langchain`
- `cd langchain`
- `git clone https://github.com/alura-es-cursos/2199-python-y-gemini-orquestando-llms-con-langchain.git`
- `sudo dnf install python3.13 python3.13-devel`
- `python3.13 -m venv .venv-gemini-3`
- `source .venv-gemini-3/bin/activate.fish`
- `cd 2199-python-y-gemini-orquestando-llms-con-langchain/`
- `pip install --upgrade pip setuptools wheel`
- `pip install -r requirements.txt`
