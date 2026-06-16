from langchain.tools import BaseTool
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from my_models import NVIDIA_LLAMA_VISION
from my_keys import NVIDIA_API_KEY
from my_helper import encode_image
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from detalles_imagen import DetallesImagen
import ast

class HerramientaAnalisisImagen(BaseTool):
    name: str = "HerramientaAnalisisImagen"

    description: str = """
    Utiliza esta herramienta siempre que te sea solicitada realizar un análisis de imagen.

    # ENTRADA REQUERIDA
    - 'nombre_imagen' (str) : Nombre de la imagen a ser analizada con extensión JPG.
    Ejemplo: test.jpg o test.jpeg
    """

    return_direct: bool = False

    def _run(self, accion):
        accion = ast.literal_eval(accion)

        camino_imagen = accion.get("nombre_imagen", "")

        llm = ChatNVIDIA(
            model = NVIDIA_LLAMA_VISION,
            api_key = NVIDIA_API_KEY
        )

        imagen = encode_image(f'datos/{camino_imagen}')

        template_analisis = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                    Asume que eres analista de imagen. Tu principal tarea consiste en: analizar una imagen
                    para extraer las informaciones mas relevantes de manera objetiva.

                    # FORMATO DE SALIDA
                    Descripción de la imagen: Tú  descripción de la imagen aquí.
                    Etiquetas: Una lista con 3 palabras-clave separadas con coma. 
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

        cadena_analisis = template_analisis | llm | StrOutputParser() # LCEL

        parse_json = JsonOutputParser(
            pydantic_object = DetallesImagen
        )

        respuesta_analisis = cadena_analisis.invoke({"imagen_informada":imagen})

        print("\nRespuesta de Análisis:\n", respuesta_analisis)

        template_respuesta = PromptTemplate(
            template =  """
            Genera un resumen, utilizando un lenguaje claro y objetivo, enfocado en el público colombiano.
            La idea es que la comunicación del resultado sea lo ás sencilla  posible, priorizando los registros
            para consultas posteriores

            # RESULTADO DE LA IMAGEN
            {respuesta_analisis_imagen}

            # FORMATO DE SALIDA
            {formato_salida}
            """,
            input_variables = ["respuesta_analisis_imagen"],

            # Como se trata de la forma de como saldrá, es una entrada parcial ("? no entiendo")
            partial_variables = {
                "formato_salida": parse_json.get_format_instructions()
            }
        )

        # llm_cohere = ChatCohere(cohere_api_key = COHERE_API_KEY)

        # cadena_resumen = template_respuesta | llm_cohere | StrOutputParser() # LCEL

        # cadena_resumen = template_respuesta | llm | StrOutputParser() # LCEL

        cadena_resumen = template_respuesta | llm | parse_json # LCEL

        cadena_compuesta = (cadena_analisis | cadena_resumen)

        respuesta = cadena_compuesta.invoke({"imagen_informada":imagen})

        print("\nRespuesta de Encadenamiento:\n", respuesta)

        return respuesta