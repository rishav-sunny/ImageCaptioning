from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration 

#Loading the processors
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

#Load the image
image_path = r'assets\Images\img6.jpg'
raw_path = Image.open(image_path).convert('RGB')

#Prepare the inputs
text = "A photograph of"
inputs = processor(raw_path, text, return_tensors = "pt")

#Generate the caption
output =  model.generate(**inputs)
print(f"Description :{processor.decode(output[0], skip_special_tokens = True)}") 
