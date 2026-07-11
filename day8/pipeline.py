class Pipeline:
    def __init__(self, steps):
        self.steps = steps

    def run(self,input_data):
        data=input_data
        for name, step in self.steps:
            data=step(data)
        return data    
    # define pipeline steps
steps = [("tokenize",lambda text:text.split()),
        ("lowercase",lambda tokens:[token.lower() for token in tokens])
    ]
    # create pipeline
pipeline = Pipeline(steps)

    # Process test
text="Large Language Models and rags from the modern genai"
processed_text=pipeline.run(text)
print(processed_text)

from transformers import pipeline as hf_pipeline
# from langchain import Pipeline

# Define Hugging Face pipeline
hf_pipeline=hf_pipeline('sentiment-analysis')
# Define LangChain pipeline steps
steps=[
    ("tokenize",lambda text:text.split()),
    ("lowercase",lambda tokens:[token.lower() for token in tokens]),
    ("sentiment",lambda tokens: hf_pipeline(" ".join(tokens)))
]
pipeline2=Pipeline(steps)
result=pipeline2.run(text)
print(result)