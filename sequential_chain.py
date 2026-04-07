from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)

prompts1 = PromptTemplate(
    template='generate a detailed report on {topic}',
    input_variables=['topic']
)

prompts2 = PromptTemplate(
    template='generate a 5 pointer summary from this \n {text}',
    input_variables=['text']
)


parser = StrOutputParser()
chain = prompts1 | model | parser |  prompts2 | model | parser

result = chain.invoke({'topic':'Layoff in india'})
print(result)