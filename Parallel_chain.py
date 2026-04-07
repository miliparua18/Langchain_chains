from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)




prompts1 = PromptTemplate(
    template='Genarate a short and simple notes from the text \n {text}',
    input_variables=['text']
)

prompts2 = PromptTemplate(
    template='generate a number of 5 questions and answers pair from the following text \n {text}',
    input_variables=['text']
)

prompts3 = PromptTemplate(
    template='Merge the provided notes and the quiz into a single documents \n notes -> {notes} and quiz -> {quiz}',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()
parallel_chain = RunnableParallel({
    'notes' : prompts1 | model | parser,
    'quiz': prompts2 | model | parser
})

marge_chain = prompts3 | model | parser

chain = parallel_chain | marge_chain

text = """ SVMs were developed in the 1990s by Vladimir N. Vapnik and his colleagues, and they published this work in a paper titled "Support Vector Method for Function Approximation, Regression Estimation, and Signal Processing"1 in 1995.

SVMs are commonly used within classification problems. They distinguish between two classes by finding the optimal hyperplane that maximizes the margin between the closest data points of opposite classes. The number of features in the input data determine if the hyperplane is a line in a 2-D space or a plane in a n-dimensional space. Since multiple hyperplanes can be found to differentiate classes, maximizing the margin between points enables the algorithm to find the best decision boundary between classes. This, in turn, enables it to generalize well to new data and make accurate classification predictions. The lines that are adjacent to the optimal hyperplane are known as support vectors as these vectors run through the data points that determine the maximal margin."""
result = chain.invoke({'text':text})

print(result)
chain.get_graph().print_ascii()