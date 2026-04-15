import torch
import gradio as gr

from transformers import pipeline

text_summary = pipeline("summarization", model="sshleifer--distilbart-cnn-12-6",
                torch_dtype=torch.bfloat16)
# model_path = ("../Models/models--sshleifer--distilbart-cnn-12-6/snapshots"
              "/a4f8f3ea906ed274767e9906dbaede7531d660ff")
# text_summary = pipeline("summarization", model=model_path,
                torch_dtype=torch.bfloat16)


# text= "William Henry Gates III (born October 28, 1955) is an American businessman and philanthropist. A pioneer of the microcomputer revolution of the 1970s and 1980s, he co-founded the software company Microsoft in 1975 with his childhood friend Paul Allen. Following Microsoft's initial public offering in 1986 and the subsequent increase in its stock price, Gates became the world's then-youngest billionaire in 1987, at age 31. Forbes magazine ranked him as the world's wealthiest person for 18 out of 24 years between 1995 and 2017, including 13 years consecutively from 1995 to 2007. Gates became the first centibillionaire in 1999, when his net worth briefly surpassed US$100 billion. According to Forbes, as of February 2026, his net worth stood at US$107.7 billion, making him the 18th-wealthiest individual in the world."
# print(text_summary(text));

def summary(input):
    output = text_summary(input)
    return output [0]['summary_text']


gr.close_all()

# demo = gr.Interface(fn=summary, inputs=["text"],outputs="text")
demo = gr.Interface(fn=summary,
                    inputs= [gr.Textbox(label="Input text to summarize", lines= 6)],
                    outputs= [gr.Textbox(label="Summarized text", lines= 4)],
                    title="TEXT SUMMARIZER",
                    description="Application is used to summarization of text ")

demo.launch()