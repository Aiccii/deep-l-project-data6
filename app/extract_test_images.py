"""Extract sample images from Fashion MNIST test set for testing the web app"""
import os
import random
from torchvision import datasets
from PIL import Image

# class names
CLASS_NAMES = ['tshirt', 'trouser', 'pullover', 'dress', 'coat',
               'sandal', 'shirt', 'sneaker', 'bag', 'ankle_boot']

# create output directory
output_dir = 'test_images'
os.makedirs(output_dir, exist_ok=True)

# load test set ( model did not see this data )
test_data = datasets.FashionMNIST(root='./data', train=False, download=True)

print(f"Test set size: {len(test_data)} images")
print(f"Extracting random samples to '{output_dir}/' folder...\n")

# extract 5 random samples per class
samples_per_class = {i: 0 for i in range(10)}
max_samples = 5

# shuffle indices for random sampling
indices = list(range(len(test_data)))
random.shuffle(indices)

for idx in indices:
    img, label = test_data[idx]
    if samples_per_class[label] < max_samples:
        # save image
        filename = f"{CLASS_NAMES[label]}_{samples_per_class[label]+1}.png"
        filepath = os.path.join(output_dir, filename)
        img.save(filepath)
        samples_per_class[label] += 1
        print(f"Saved: {filename}")

    # check if we have enough samples
    if all(count >= max_samples for count in samples_per_class.values()):
        break

print(f"\nDone! Extracted {sum(samples_per_class.values())} images to '{output_dir}/'")
print("\nThese are original Fashion MNIST test images (white on black).")
print("When testing in the web app, turn OFF 'Invert colors' for these images.")
