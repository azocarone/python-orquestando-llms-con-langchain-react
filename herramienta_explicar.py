from langchain.tools import BaseTool
from langchain_cohere import ChatCohere
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from my_keys import COHERE_API_KEY
import ast

class HerramientaExplicar(BaseTool):
    name: str = "HerramientaExplicar"

    # =====================================================================
    # PROMPT CON PROBLEMAS (VER DOCUMENTACIÓN)
    # =====================================================================
    #description: str = """
    #Utiliza esta herramienta siempre que te sea solicitada la explicación de un contenido a las personas.
    #
    # ENTRADA REQUERIDA
    #- 'tema' (str) : Tema principal informado en la pregunta del usuario.
    #"""

    description: str = """
    Utiliza esta herramienta cuando el usuario solicite una explicación.

    La entrada DEBE ser un diccionario Python serializado con la estructura:

    {'tema': '<tema_a_explicar>'}

    Ejemplo:

    {'tema': 'Python'}

    IMPORTANTE:
    Nunca envíes únicamente el texto del tema.
    Siempre envía el diccionario completo.
    """

    return_direct: bool = True

    def _run(self, accion):
        accion = ast.literal_eval(accion)
        tema_parametro = accion.get("tema", "") # El prompt fallaba aquí.

        llm = ChatCohere(
            api_key = COHERE_API_KEY
        )

        template_respuesta = PromptTemplate(
            template="""
            Asume el papel de un profesor con aspectos de didáctica del usuario.
            
            1. Elabora una explicación sobre el tema {tema} que sea de fácil compresión para estudiantes de secundaria.
            2. Utiliza ejemplos cotidianos para volver la explicación más sencilla.
            3. En caso de que surja algún recurso para apoyar la explicación, recuerda el escenario del contexto colombiano.
            4. En caso que presentes algún script de código, se didáctico y utiliza Python.

            tema pregunta: {tema}
            """,
            input_variables = ["tema"]
        )

        cadena = template_respuesta | llm | StrOutputParser()

        respuesta = cadena.invoke({"tema" : tema_parametro})

        return respuesta