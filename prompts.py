from langchain_core.prompts import PromptTemplate

# =====================================================================
# BUENA PRÁCTICA: PLANTILLA LOCAL PARA EL AGENTE REACT
# =====================================================================
# Estructura exacta que utiliza el hub público "hwchase17/react".
# Al tenerla de forma local, el código es inmune a cambios externos y 100% seguro.

_TEMPLATE_REACT = """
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
"""

PROMPT_REACT = PromptTemplate.from_template(_TEMPLATE_REACT)