# Agente Orquestador con LangChain y ReAct

El patrón **ReAct (Reason + Act)** es uno de los pilares fundamentales para construir aplicaciones autónomas y confiables en el ecosistema de IA actual.

<div align="center">
  <img src="../assets/img/agente_orquestador_react.png" alt="Guía del Agente Orquestador ReAct" style="max-width: 80%; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.2);">
</div>

---

## 1. Explicación Conceptual Didáctica

Para comprender un agente orquestador, imaginemos a un **Director de Orquesta**. El director no toca los instrumentos (las herramientas), ni compone la música desde cero en tiempo real; su trabajo consiste en leer la partitura (el prompt), escuchar cómo suena el conjunto y señalarle con precisión al violinista o al trompetista exactamente cuándo y cómo intervenir para que la obra final sea perfecta.

En el desarrollo de software, el **Agente Orquestador** cumple este mismo rol: le otorga a la aplicación la autonomía necesaria para interactuar con el entorno mediante herramientas externas, evaluando en cada paso si ha logrado resolver la solicitud del usuario o si requiere ejecutar una nueva acción.

### El Ciclo ReAct: Thought, Action, Observation

El algoritmo ReAct (Sinergizando el razonamiento y la acción) funciona bajo un bucle iterativo de tres pasos interconectados:

* **Thought (Pensamiento):** El modelo de lenguaje (LLM) analiza la entrada actual y razona sobre su situación. Se pregunta a sí mismo: *"¿Qué necesito hacer para resolver esto? ¿Tengo alguna herramienta que me ayude?"*.
* **Action (Acción):** Tras el razonamiento, el agente toma una decisión y selecciona una herramienta específica de su catálogo (por ejemplo, ejecutar una consulta a base de datos o llamar a una función de análisis de imagen). Determina además los parámetros exactos (inputs) que requiere dicha herramienta.
* **Observation (Observación):** Es el resultado que devuelve la herramienta tras ser ejecutada. El agente "observa" este nuevo fragmento de información, el cual se inyecta de regreso al contexto del LLM para iniciar un nuevo ciclo de pensamiento.

Este ciclo de *Pensamiento $\rightarrow$ Acción $\rightarrow$ Observación* se repite de forma autónoma las veces que sea necesario ($N$ veces) hasta que el agente llega al pensamiento definitivo: *"Ya tengo la información necesaria para responder"*, generando así la **Respuesta Final**.

### El Rol de LangChain como Motor Orquestador

**LangChain** actúa aquí como la infraestructura o el "chasis" de la aplicación. Por sí solo, un modelo de lenguaje como Gemini Flash es únicamente un predictor de texto avanzado; no sabe invocar funciones de Python ni leer archivos locales.

LangChain proporciona las abstracciones lógicas (`AgentExecutor`, `BaseTool`, etc.) para conectar el cerebro lógico (el LLM de Google) con las capacidades operativas (el código de la herramienta de análisis). Gobierna el flujo de datos, inyecta el historial en la memoria del agente (`agent_scratchpad`) y fuerza al LLM a seguir la estructura sintáctica del patrón ReAct.

---

## 2. Arquitectura del Proyecto (Paso a Paso)

El sistema propuesto está compuesto por una arquitectura modular de tres archivos independientes que interactúan de forma secuencial.

### Mapa de Interacción de Archivos

```
[ main.py ] (Punto de entrada y ejecutor del bucle)
     │
     ├──> [ orquestador.py ] (Configura el LLM, descarga el prompt ReAct y define el Agente)
     │         │
     │         └──> [ herramienta_analisis_imagen.py ] (Ejecuta la lógica de codificación y análisis)

```

### Secuencia Cronológica de Ejecución

1. **Inicio en `main.py`:** Se instancia la clase `AgenteOrquestador` y se envuelve dentro de un `AgentExecutor`, configurando la pregunta inicial: *"Realiza el análisis de la imagen ejemplo_grafico.jpg"*.
2. **Activación del Orquestador (`orquestador.py`):** El agente recibe la pregunta del usuario. Accede a la plantilla extraída del hub de LangChain (`hwchase17/react`) que define las reglas del juego.
3. **Primer Razonamiento (Thought):** El LLM (Gemini Flash) analiza el string de la pregunta. Razona que requiere procesar una imagen y que cuenta con una lista de herramientas disponibles que contiene exclusivamente a `HerramientaAnalisisImagen`.
4. **Decisión de Acción (Action):** El agente emite una estructura de texto donde indica que la acción a tomar es llamar a `"HerramientaAnalisisImagen"` y define el parámetro en formato JSON: `{"nombre_imagen": "ejemplo_grafico.jpg"}`.
5. **Ejecución de la Herramienta (`herramienta_analisis_imagen.py`):** El control pasa a la función `_run()`. El string se valida y convierte mediante el módulo `ast.literal_eval`. Se busca el archivo en la ruta local (`datos/ejemplo_grafico.jpg`), se convierte a Base64 mediante `encode_image` y se envía a una cadena interna de LangChain que interroga a Gemini Flash como analista visual. El resultado se parsea a JSON con instrucciones de Pydantic (`DetallesImagen`).
6. **Captura de la Observación (Observation):** La herramienta retorna un resumen estructurado enfocado en el público colombiano. Este resultado es capturado por el `AgentExecutor` y etiquetado como `Observation`.
7. **Evaluación Final y Cierre:** El agente lee la observación. Realiza un último razonamiento (`Thought`): *"La herramienta de análisis de imagen ya me proporcionó la descripción y etiquetas, lo que responde a la pregunta"*. Detiene el bucle y emite el `Final Answer` que `main.py` imprime en la consola.

---

## 3. Extracción y Documentación de Código Fuente

A continuación, se detalla el código fuente exacto estructurado en los tres archivos del proyecto, acompañado de comentarios minuciosos en cada línea clave.

### Formato del Prompt de ReAct (`hwchase17/react`)

Este es el esqueleto de texto plano extraído del Hub de LangChain que rige el comportamiento cognitivo del modelo:

```txt
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}

```

---

### Código 1: `orquestador.py`

```python
from langchain.google_genai import ChatGoogleGenerativeAI
from langchain.cohere import ChatCohere
from my_models import GEMINI_FLASH
from my_keys import GEMINI_API_KEY, COHERE_API_KEY
from langchain.globals import set_debug
from langchain import hub
from langchain.agents import create_react_agent
from langchain.tools import Tool
from herramienta_analisis_imagen import HerramientaAnalisisImagen

# Configuración global del modo depuración. 
# Si se establece en True, muestra los estados internos del prompt en consola.
set_debug(False)

class AgenteOrquestador:
    def __init__(self):
        # Inicialización del modelo de lenguaje principal (LLM) usando el SDK de Google en LangChain.
        self.llm = ChatGoogleGenerativeAI(
            api_key=GEMINI_API_KEY,
            model=GEMINI_FLASH
        )
        
        # Instanciación de la herramienta personalizada de análisis de imágenes.
        herramienta_analisis_imagen = HerramientaAnalisisImagen()
        
        # Definición del catálogo de herramientas que el agente tiene permitido utilizar.
        # Se encapsula dentro de la clase genérica 'Tool' de LangChain asignando sus propiedades nativas.
        self.tools = [
            Tool(
                name=herramienta_analisis_imagen.name,
                func=herramienta_analisis_imagen.run, # Método estándar de ejecución de la herramienta
                description=herramienta_analisis_imagen.description,
                return_direct=herramienta_analisis_imagen.return_direct
            )
        ]
        
        # 'hub.pull' descarga un prompt preconfigurado desde el repositorio público de LangChain.
        # "hwchase17/react" contiene las instrucciones precisas para forzar al LLM a responder en el formato ReAct.
        prompt = hub.pull("hwchase17/react")
        
        # 'create_react_agent' es la función constructora que combina el LLM, las herramientas
        # y el prompt descargado para instanciar la lógica interna del agente estructurado.
        self.agente = create_react_agent(self.llm, self.tools, prompt)

```

---

### Código 2: `herramienta_analisis_imagen.py`

```python
from langchain.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from my_models import GEMINI_FLASH
from my_keys import GEMINI_API_KEY, COHERE_API_KEY
from my_helper import encode_image
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from detalles_imagen import DetallesImagen
import ast

# 'BaseTool' es la clase abstracta de LangChain de la cual deben heredar todas las herramientas personalizadas
# para asegurar compatibilidad con interfaces tipadas de Pydantic v2 en la definición de atributos de clase.
class HerramientaAnalisisImagen(BaseTool):
    # Declaraciones estáticas requeridas por LangChain para informar al LLM sobre la existencia de la herramienta.
    name: str = "HerramientaAnalisisImagen"
    description: str = """
        Utiliza esta herramienta siempre que te sea solicitado realizar un análisis de imagen.
        # ENTRADAS REQUERIDAS
        ---
        - 'nombre_imagen' (str) : Nombre de la imagen a ser analizada con extensión JPG.
        Ejemplo: test.jpg o test.jpeg
"""
    # 'return_direct' controla el flujo posterior. Si es False, el resultado vuelve al agente para que lo procese.
    # Si fuese True, el resultado de esta herramienta terminaría la ejecución completa y se entregaría directo al usuario.
    return_direct: bool = False

    # El método '_run' es la implementación obligatoria de la interfaz BaseTool encargada de ejecutar la lógica interna.
    def _run(self, accion):
        # 'ast.literal_eval' analiza de forma segura el string recibido de la acción (enviado por el LLM)
        # y lo convierte forzosamente en un diccionario sintáctico de Python (JSON).
        accion = ast.literal_eval(accion)
        
        # Extracción segura del nombre del archivo utilizando una cadena vacía como valor por defecto.
        camino_imagen = accion.get("nombre_imagen", "")
        
        # Configuración del motor local para el procesamiento visual de la imagen.
        llm = ChatGoogleGenerativeAI(
            api_key=GEMINI_API_KEY,
            model=GEMINI_FLASH
        )

        # Invocación de la función auxiliar para codificar la imagen local a su representación en Base64.
        imagen = encode_image(f'datos/{camino_imagen}')

        # Definición del template para la primera fase: Extracción objetiva y generación de etiquetas.
        template_analisis = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    Asume que eres analista de imagenes. Tu principal tarea consiste en: analizar una imagen
                    para extraer las informaciones más relevantes de manera objetiva.

                    # FORMATO DE SALIDA
                    Descripción de la imagen: Tu descripción de la imagen aquí.
                    Etiquetas: Una lista con 3 palabras-clave separadas con comas.
                    """
                ),
                (
                    "user",
                    [
                        {
                            "type": "text",
                            "text": "Describe la imagen: "
                        },
                        {
                            "type": "image_url",
                            "image_url": "data:image/jpeg;base64,{imagen_informada}"
                        }
                    ]
                )
            ]
        )

        # Creación de la primera cadena secuencial usando el lenguaje de expresión de LangChain (LCEL).
        cadena_analisis = template_analisis | llm | StrOutputParser()

        # Instanciación del parser que inyectará las directrices de formato JSON basadas en la clase DetallesImagen.
        parser_json = JsonOutputParser(pydantic_object=DetallesImagen)

        # Definición del segundo prompt encargado de tropicalizar la respuesta para el público de Colombia.
        template_respuesta = PromptTemplate(
            template="""
            Genera un resumen, utilizando un lenguaje claro y objetivo, enfocado en el publico colombiano.
            La idea es que la comunicación del resultado sea lo más sencilla posible, priorizando los registros
            para consultas posteriores.

            #RESULTADO DE LA IMAGEN
            {respuesta_analisis_imagen}

            #FORMATO DE SALIDA
            {formato_salida}
            """,
            input_variables=["respuesta_analisis_imagen"],
            partial_variables={
                "formato_salida": parser_json.get_format_instructions()
            }
        )

        # Segundas cadenas secuenciales de procesamiento y estructuración.
        cadena_resumen = template_respuesta | llm | parser_json

        # Conexión final: La salida de la cadena de análisis alimenta directamente la entrada de la cadena de resumen.
        cadena_compuesta = cadena_analisis | cadena_resumen

        # Ejecución del pipeline completo inyectando los datos de la imagen codificada.
        respuesta = cadena_compuesta.invoke({"imagen_informada": imagen})
        
        return respuesta

```

---

### Código 3: `main.py`

```python
from langchain.agents import AgentExecutor
from orquestador import AgenteOrquestador

def main():
    # Instanciación de nuestra arquitectura orquestadora.
    agente = AgenteOrquestador()
    
    # 'AgentExecutor' es el entorno de ejecución en tiempo real de LangChain.
    # Se encarga de tomar el agente abstracto, proveerle las herramientas físicas, gestionar los bucles, 
    # manejar errores y controlar el nivel de verbosidad ('verbose=True') para imprimir el ciclo ReAct en consola.
    ejecutor = AgentExecutor(
        agent=agente.agente,
        tools=agente.tools,
        verbose=True
    )
    
    # Definición del prompt de entrada del usuario final.
    pregunta = "Realiza el análisis de la imagen ejemplo_grafico.jpg"
    
    # El método 'invoke' inicia formalmente el proceso iterativo pasándole el input bajo el formato de diccionario esperado.
    respuesta = ejecutor.invoke({"input": pregunta})
    
    # Impresión en pantalla del resultado final consolidado.
    print(respuesta)

if __name__ == "__main__":
    main()

```

---

## 4. Plantilla Textual Estructurada para Infografía

Puedes copiar y pegar de manera íntegra el siguiente bloque de texto plano directamente en tus herramientas de diseño o Canva. Modela el flujo real que siguió el agente orquestador durante la clase práctica:

```txt
|========================================================================================|
|                           EL CICLO ReAct EN ACCIÓN (PASO A PASO)                       |
|========================================================================================|
                                             
    [ INPUT DEL USUARIO ] 
    "Realiza el análisis de la imagen ejemplo_grafico.jpg"
                     │
                     ▼
+────────────────────────────────────────────────────────────────────────────────────────+
| 1. THOUGHT (PENSAMIENTO DEL AGENTE)                                                    |
|                                                                                        |
| "Necesito usar la herramienta de análisis de imagen para analizar la imagen            |
|  ejemplo_grafico.jpg. Debe proporcionar el nombre de la imagen como entrada."          |
+────────────────────────────────────────────────────────────────────────────────────────+
                     │
                     ▼
+────────────────────────────────────────────────────────────────────────────────────────+
| 2. ACTION (ACCIÓN SELECCIONADA)                                                        |
|                                                                                        |
| Tool: HerramientaAnalisisImagen                                                        |
| Action Input: {"nombre_imagen": "ejemplo_grafico.jpg"}                                 |
+────────────────────────────────────────────────────────────────────────────────────────+
                     │
                     ▼
+────────────────────────────────────────────────────────────────────────────────────────+
| 3. OBSERVATION (RESULTADO DE LA HERRAMIENTA)                                           |
|                                                                                        |
| Título: "Aumento del uso de teléfonos inteligentes en Colombia"                         |
| Descripción: Gráfica que muestra el incremento constante del porcentaje de la           |
| población colombiana con teléfonos inteligentes entre 2010 y 2020.                     |
| Etiquetas: [teléfonos inteligentes, Colombia, penetración móvil]                        |
+────────────────────────────────────────────────────────────────────────────────────────+
                     │
                     ▼
+────────────────────────────────────────────────────────────────────────────────────────+
| 4. THOUGHT (RAZONAMIENTO DE CIERRE)                                                    |
|                                                                                        |
| "La herramienta de análisis de imagen está proporcionando la descripción y etiquetas  |
|  de la imagen, lo que responde a la pregunta."                                         |
+────────────────────────────────────────────────────────────────────────────────────────+
                     │
                     ▼
    [ FINAL ANSWER (RESPUESTA DEFINITIVA) ]
    "La imagen ejemplo_grafico.jpg es una gráfica que muestra el aumento del uso de 
     teléfonos inteligentes en Colombia entre 2010 y 2020, indicando un crecimiento 
     constante durante ese periodo. Las etiquetas asociadas son teléfonos 
     inteligentes, Colombia, penetración móvil."

|========================================================================================|

```