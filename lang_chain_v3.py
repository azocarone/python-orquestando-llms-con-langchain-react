from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage
from my_models import NVIDIA_DEEPSEEK
from my_keys import NVIDIA_API_KEY, COHERE_API_KEY

user_prompt = "Cuáles canales colombianos de YouTube me recomiendas para saber más sobre teléfonos inteligentes"
separator = "\n---\n"

llm = ChatNVIDIA(
    model = NVIDIA_DEEPSEEK,
    api_key = NVIDIA_API_KEY
)

response = llm.invoke([HumanMessage(content=user_prompt)])

print(separator)
print("DEEPSEEK (Respuesta Final):\n", response.content, separator)

llm = ChatCohere(
    cohere_api_key = COHERE_API_KEY
)

response = llm.invoke([HumanMessage(content=user_prompt)])

print(separator)
print("COHERE (Respuesta Final):\n", response.content, separator)