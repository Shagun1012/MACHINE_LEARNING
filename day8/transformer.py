
from transformers import pipeline
# Load pre-trained model
generator = pipeline('text-generation', model='gpt2')
####
# Generate text
text = generator("Once upon a time",num_return_sequences=20)
print(text)


from diffusers import StableDiffusionPipeline
import torch
import matplotlib.pyplot as plt
model_id1="dreamlike-art/dreamlike-diffusion-1.0"
#model_id2 = "stabilityai/stable-diffusion-xl-base-1.0"

pipe = StableDiffusionPipeline.from_pretrained(model_id1, torch_dtype=torch.float16, use_safetensors=True)
#pipe=pipe.to("cuda")

def generate_image(pipe,prompt,params):
    img=pipe(prompt,**params).images
    num_images=len(img)
    if num_images>1:
        fig, ax = plt.subplots(nrows=1, ncols=num_images)
        for i in range(num_images):
            ax[i].imshow(img[i])
            ax[i].axis('off')
    else:
        fig=plt.figure()
        plt.imshow(img[0])
        plt.axis('off')
    plt.tight_layout()
prompt="A beautiful landscape with mountains and a river"  
params = {"num_inference_steps": 100}
generate_image(pipe,prompt,params)