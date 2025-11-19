from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

# update the Langsmith project name
os.environ['LANGCHAIN_PROJECT'] = 'Sequential Chain Demo'

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model1 = ChatOpenAI(model="gpt-4.1-nano", temperature=0.7)

model2 = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.7)

parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

# add additional tags and metadata
config = {
    "run_name": "langchain_summarization", # this will be the run name in LangSmith
    "tags": ["summarization", "langchain", "India", "Unemployment"],
    "metadata": {"model1": "gpt-4.1-nano", "model2": "gemini-2.0-flash"}
}

result = chain.invoke({'topic': 'Unemployment in India'}, config=config)

print(result)
