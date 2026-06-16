from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage
from my_models import NVIDIA_DEEPSEEK
from my_keys import NVIDIA_API_KEY, COHERE_API_KEY

user_prompt = "Cuáles canales colombianos de YouTube me recomiendas para saber más sobre teléfonos inteligentes"
messages = [HumanMessage(content=user_prompt)]
separator = "\n" + "-" * 40 + "\n"

modelos = {
    "DEEPSEEK (NVIDIA)": ChatNVIDIA(
        model = NVIDIA_DEEPSEEK,
        api_key = NVIDIA_API_KEY,
    ),
    "COHERE": ChatCohere(
        cohere_api_key = COHERE_API_KEY
    )
}

for nombre, llm in modelos.items():
    print(f"Invocando {nombre}...")
    response = llm.invoke(messages)
    
    print(separator)

    print(f"=== RESPUESTA FINAL ({nombre}) ===\n{response.content}")
    print(separator)