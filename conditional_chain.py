from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)

class Feedback(BaseModel):
    Sentiment : Literal["positive","negative","neutral"] = Field(description="Give the sentiment based on this feedback")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template='classify the sentiment of the following feedback into positive Negative Neutral \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction': parser2.get_format_instructions}
)

prompt2 = PromptTemplate(
    template='write an appropiate sentence for positive sentiment \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='write an appropiate sentence for negative sentiment \n {feedback}',
    input_variables=['feedback']
)


prompt4 = PromptTemplate(
    template='write an appropiate sentence for neutral sentiment \n {feedback}',
    input_variables=['feedback']
)

parser1 = StrOutputParser()

branch_chain = RunnableBranch(
    (lambda x:x.Sentiment == 'positive', prompt2 | model | parser1),
    (lambda x:x.Sentiment == 'negative', prompt3 | model | parser1),
    (lambda x:x.Sentiment == 'neutral', prompt4 | model | parser1),
    RunnableLambda(lambda x: "could not find sentiment")
)


classifier_chain = prompt1 | model | parser2
chain = classifier_chain | branch_chain
result = chain.invoke({'feedback': 'This is a very useful mobile phone'})
print(result)

chain.get_graph().print_ascii()
