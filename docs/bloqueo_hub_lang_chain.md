# Bloqueo de Seguridad en el Hub de LangChain

## Solución de Seguridad para el Aviso de Langchain ReAct

El error experimentando se debe a una política de seguridad reciente en el **SDK de LangSmith**. Por defecto, ya no se permite descargar prompts públicos compartidos (`hwchase17/react`) de forma directa porque podrían contener objetos serializados no seguros, a menos que se indique explícitamente que se confía en el origen.

Además, la advertencia (`LangChainDeprecationWarning`) indica que `langchain_classic.hub.pull` está en desuso y se debe migrar a la librería moderna de **LangSmith**.

A continuación, cómo solucionar ambos problemas actualizando el archivo `orquestador.py`.

---

## Solución en `orquestador.py`

1. **Instalación:** Asegúrarse de tener instalada la librería oficial de **LangSmith** en el entorno virtual:

```bash
pip install langsmith

```

2. **Modificación del código:** Reemplazar la importación del hub antiguo e inicializar el cliente de **LangSmith** pasando el parámetro `dangerously_pull_public_prompt=True` tal como lo solicita el error.

Aquí el código corregido para `orquestador.py`:

```python
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from my_models import NVIDIA_LLAMA_VISION
from my_keys import NVIDIA_API_KEY
from langchain_core.globals import set_debug
from langchain_classic.agents import create_react_agent, Tool
from herramienta_analisis_imagen import HerramientaAnalisisImagen

# 1. Importar el cliente oficial de LangSmith
from langsmith import Client

set_debug(False)

class AgenteOrquestador:
    def __init__(self):
        self.llm = ChatNVIDIA(
            api_key = NVIDIA_API_KEY,
            model = NVIDIA_LLAMA_VISION
        )

        herramienta_analisis_imagen = HerramientaAnalisisImagen()

        self.tools = [
            Tool(
                name = herramienta_analisis_imagen.name,
                func = herramienta_analisis_imagen.run,
                description = herramienta_analisis_imagen.description,
                return_direct = herramienta_analisis_imagen.return_direct
            )
        ]

        # 2. Inicializar el cliente y descargar el prompt aceptando el riesgo de seguridad
        client = Client()
        prompt = client.pull_prompt("hwchase17/react", dangerously_pull_public_prompt=True)

        self.agente = create_react_agent(self.llm, self.tools, prompt)

```

---

## Razones para no Emplear Hub

La razón por la cual la comunidad de **LangChain** y **LangSmith** tomó la decisión de restringir la descarga directa de prompts mediante el método tradicional del "Hub" (`hub.pull`) se reduce principalmente a **dos factores críticos: seguridad en la ejecución de código y la evolución de las buenas prácticas de desarrollo (DevOps) en Inteligencia Artificial.**

Aquí explico detalladamente los motivos técnicos detrás de este cambio:

---

### 1. El riesgo de seguridad (Inyección de código y Deserialización)

El problema principal no es el texto del prompt en sí, sino **cómo se almacena y se procesa** dentro del ecosistema de **LangChain**.

Muchos prompts avanzados en el Hub público no son solo cadenas de texto plano; contienen configuraciones complejas, definiciones de herramientas, esquemas de validación e incluso objetos de Python serializados.

* **El peligro:** Si un usuario malintencionado sube un prompt modificado al Hub público bajo un nombre engañoso, y tu aplicación lo descarga e intenta deserializarlo automáticamente, podría abrir la puerta a una vulnerabilidad de **Ejecución Remota de Código (RCE)** en tu servidor.
* **La postura actual:** Al obligarte a usar `dangerously_pull_public_prompt=True`, el SDK está forzando a firmar una "responsabilidad digital". Básicamente, dice: *"Asegúrate de que confías plenamente en el autor de este prompt (`hwchase17`), porque si alguien vulnera esa cuenta o altera el prompt, tu código lo ejecutará a ciegas"*.

---

### 2. El Hub antiguo (`langchain_classic`) está en desuso

Originalmente, el Hub de LangChain era un repositorio comunitario monolítico y algo informal. Con el nacimiento y maduración de **LangSmith** (la plataforma de nivel empresarial para monitoreo y ciclo de vida de LLMs), la gestión de prompts se trasladó allí.

El paquete antiguo no estaba preparado para las auditorías de seguridad modernas. Al migrar al SDK de LangSmith (`from langsmith import Client`), se gana un control mucho más estricto, mejor manejo de versiones y la infraestructura necesaria para entornos de producción reales.

---

### 3. La buena práctica: Control de versiones y estabilidad

Depender de un prompt público y dinámico alojado en internet para que la aplicación funcione es un antipatrón en el desarrollo de software (especialmente en producción).

* Si el creador del prompt `hwchase17/react` decide actualizar el texto, cambiar las variables de entrada o borrarlo, **la aplicación se rompería instantáneamente** sin que se haya tocado una sola línea del código.
* Al usar un cliente formal como el de **LangSmith**, se promueve que en lugar de usar prompts de terceros, se cree el propio prompt en la organización de LangSmith, se congele en una versión específica (ej. `tu_usuario/mi-react-prompt:v1`) o, mejor aún, se guarde localmente en el código.

---

## ¿Cuál es la Alternativa Recomendada si no se Quiere Usar el Hub?

Si se prefiere no depender de conexiones externas ni alertas de seguridad para algo tan vital como el prompt de tu **agente ReAct**, la mejor práctica es **definir el prompt directamente en el código** usando texto plano.

El prompt clásico de ReAct (`hwchase17/react`) es sumamente sencillo. Puedes replicarlo localmente en el inicializador así:

```python
from langchain_core.prompts import PromptTemplate

# El prompt exacto que descarga el Hub tradicional de ReAct
template_react = """Answer the following questions as best you can. You have access to the following tools:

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
Thought:{agent_scratchpad}"""

# Crear el objeto prompt de forma local y 100% segura
prompt = PromptTemplate.from_template(template_react)

```

**Ventajas de hacerlo local:**

* El código corre más rápido (se ahorra una petición HTTP a los servidores de LangSmith cada vez que arranca el agente).
* Es 100% seguro y privado.
* Se tiene control absoluto para traducir las instrucciones del agente al español si se desea, optimizando su comportamiento para el caso de uso.

---

## Profundizando en el Tema

Es fundamental entender el trasfondo estratégico y técnico de por qué **LangChain** dicha decisión. No se trata de un simple capricho de seguridad; es parte de una reestructuración profunda de todo su ecosistema de desarrollo.

Aquí se tiene una radiografía completa de la situación entre el **Hub antiguo** y **LangSmith** para internalizar el análisis:

---

### 1. La Evolución: De un Repositorio Comunitario a una Plataforma Corporativa

En los inicios de LangChain, el **Prompt Hub** (manejado por el paquete `langchain_classic.hub`) nació como un espacio abierto, casi como un "Pastebin" o un repositorio público de Git sin muchos filtros. Cualquier desarrollador podía subir plantillas de prompts para compartirlas con la comunidad.

Sin embargo, a medida que la Inteligencia Artificial entró en entornos empresariales y de producción, este modelo centralizado y abierto generó serios dolores de cabeza:

* **Falta de Gobernanza:** No había un control estricto sobre quién modificaba qué. Depender de la cuenta de un tercero (como `hwchase17`) para que la infraestructura de tu empresa funcione violaba cualquier estándar de arquitectura limpia.
* **El Nacimiento de LangSmith:** LangChain evolucionó hacia una plataforma SaaS comercial llamada **LangSmith**, diseñada específicamente para el ciclo de vida de aplicaciones con LLMs (DevOps para IA). LangSmith absorbió el Hub, transformándolo en un sistema de gestión de prompts profesional con control de versiones avanzado, pruebas automáticas y despliegue seguro.

---

### 2. El Problema Técnico de Fondo: El Peligro de las Plantillas Inteligentes

El motivo exacto del bloqueo de seguridad se debe a que un prompt en LangChain **no es solo texto**. El formato interno en el que se guardan y transmiten muchas de estas plantillas permite incluir objetos complejos serializados de Python (estructuras de datos, configuraciones de parsers de salida, o esquemas de herramientas).

Cuando tu aplicación ejecuta un comando tradicional como `hub.pull()`, el SDK realiza una petición a internet, descarga ese archivo y luego **lo deserializa en tu memoria**.

* **El Vector de Ataque:** Si un atacante lograra vulnerar una cuenta popular en el Hub e inyectara código malicioso estructurado dentro del objeto serializado del prompt, cualquier servidor en el mundo que hiciera `hub.pull()` de esa plantilla **ejecutaría ese código de manera remota (RCE)** en su propio entorno virtual.
* **La Solución de LangSmith:** Para mitigar esto, LangSmith migró el control al SDK oficial (`from langsmith import Client`) y bloqueó por defecto la carga de cualquier prompt que no pertenezca a tu propia organización privada, obligándote a usar explícitamente el parámetro `dangerously_pull_public_prompt=True` bajo tu propio riesgo.

---

### 3. ¿Hacia dónde va el ecosistema? (Buenas Prácticas para un Proyecto)

Si se está estructurando un proyecto con miras a algo más robusto o académico, la recomendación de la industria actual es alejarse por completo de la dependencia dinámica de prompts externos en la fase de producción. Las alternativas estándar hoy en día son:

#### A. Gestión Local (Código Puro)

Guardar los prompts de los agentes directamente como constantes en archivos de configuración del código (por ejemplo, un archivo `prompts.py`). Esto garantiza que la aplicación funcionará de manera idéntica hoy, mañana y en diez años, sin depender de que los servidores de LangSmith estén activos o de que el dueño del prompt decida borrarlo.

#### B. Hub Privado en LangSmith

Al preferir las ventajas de gestionar los prompts de forma visual en la web de LangSmith (para que personas no técnicas puedan editar el texto sin tocar el código), la práctica correcta es:

1. Crear una cuenta gratuita en LangSmith.
2. Copiar el prompt público al propio espacio de trabajo privado (ej: `tu_usuario/mi-agente-react`).
3. Descargarlo en el código usando credenciales privadas (una API Key de LangSmith). Al ser de tu propiedad, el SDK no arrojará ninguna advertencia de seguridad.

Esta transición refleja cómo el desarrollo con LLMs ha dejado de ser un terreno puramente experimental de "juntar piezas de código rápido" para convertirse en una disciplina de software formal y con estrictas auditorías de seguridad.