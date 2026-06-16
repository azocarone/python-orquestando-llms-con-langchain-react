from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from langchain_cohere import ChatCohere
from my_models import NVIDIA_LLAMA_VISION
from my_keys import NVIDIA_API_KEY
from langchain_core.globals import set_debug
# from langchain_classic import hub
from langchain_classic.agents import create_react_agent, Tool
# from langchain_core.prompts import PromptTemplate
from herramienta_analisis_imagen import HerramientaAnalisisImagen
from prompts import PROMPT_REACT
from herramienta_explicar import HerramientaExplicar

set_debug(False)

class AgenteOrquestador:
    def __init__(self):
        # Inicialización del modelo de lenguaje (LLM)
        self.llm = ChatNVIDIA(
            api_key = NVIDIA_API_KEY,
            model = NVIDIA_LLAMA_VISION
        )

        # Inicialización de la herramienta personalizada de análisis de imagen
        herramienta_analisis_imagen = HerramientaAnalisisImagen()

        herramienta_explicar = HerramientaExplicar()

        self.tools = [
            Tool(
                name = herramienta_analisis_imagen.name,
                func = herramienta_analisis_imagen.run,
                description = herramienta_analisis_imagen.description,
                return_direct = herramienta_analisis_imagen.return_direct
            ),
            Tool(
                name = herramienta_explicar.name,
                func = herramienta_explicar.run,
                description = herramienta_explicar.description,
                return_direct = herramienta_explicar.return_direct
            )
        ]

        # prompt = hub.pull("hwchase17/react")

        self.agente = create_react_agent(self.llm, self.tools, PROMPT_REACT)