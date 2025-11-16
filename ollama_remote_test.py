import requests
from langchain_ollama import ChatOllama

base_url = "http://localhost:11434"
llm = ChatOllama(base_url=base_url, model="gemma3:270m", temperature=0)
response = llm.invoke("Who are you?")
print(response)



# url = base_url + "/api/generate"
# headers = {
#   "Content-Type": "application/json"
# }

# data = {
#   "model": "gemma3:270m",
#   "prompt": "Who are you?",
#   "stream": False,
#   "temperature": 0.7,
# }

# response = requests.post(url, headers=headers, json=data)
# response.raise_for_status()
# response_json = response.json()
# print(response_json['response'])