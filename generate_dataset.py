from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance
import random
import json

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"

IMAGES_PER_CLASS = 250
IMAGE_SIZE = 256
SEED = 42

CLASSES = [
    "normal",
    "missing_pixels",
    "unexpected_pixels",
    "multiple_anomalies"
]

REFERENCE = [
    "00111100",
    "01100110",
    "11000011",
    "11000011",
    "01100110",
    "11000011",
    "11000011",
    "01111110"
]

COLORS = [
    (0, 220, 255),
    (30, 255, 100),
    (255, 170, 20),
    (255, 70, 90)
]


def make_reference():
    return [
        [pixel == "1" for pixel in row]
        for row in REFERENCE
    ]


def create_display(category):
    grid = make_reference()

    original_lit = [
        (r, c)
        for r in range(8)
        for c in range(8)
        if grid[r][c]
    ]

    original_unlit = [
        (r, c)
        for r in range(8)
        for c in range(8)
        if not grid[r][c]
    ]

    if category in ["missing_pixels", "multiple_anomalies"]:
        count = random.randint(2, 5)

        for r, c in random.sample(original_lit, count):
            grid[r][c] = False

    if category in ["unexpected_pixels", "multiple_anomalies"]:
        count = random.randint(2, 5)

        for r, c in random.sample(original_unlit, count):
            grid[r][c] = True

    return grid


def render_image(grid, style):
    image = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        style["background"]
    )

    draw = ImageDraw.Draw(image)

    draw.rounded_rectangle(
        (18, 18, 238, 238),
        radius=12,
        fill=(7, 10, 15),
        outline=(85, 95, 110),
        width=3
    )

    scale = 25
    margin = 28

    led_color = style["led_color"]

    for r in range(8):
        for c in range(8):
            x = margin + c * scale
            y = margin + r * scale

            if grid[r][c]:
                fill = led_color
            else:
                fill = (25, 30, 38)

            draw.ellipse(
                (x + 3, y + 3, x + 22, y + 22),
                fill=fill
            )

    image = ImageEnhance.Brightness(image).enhance(
        style["brightness"]
    )

    return image


def main():
    random.seed(SEED)

    for category in CLASSES:
        folder = DATASET_DIR / category
        folder.mkdir(parents=True, exist_ok=True)

        for old_image in folder.glob("*.png"):
            old_image.unlink()

    backgrounds = [
        (12, 16, 23),
        (22, 27, 35),
        (30, 34, 42),
        (15, 20, 28)
    ]

    for number in range(1, IMAGES_PER_CLASS + 1):

        # One shared visual style for all four classes
        # in this image group.
        style = {
            "background": random.choice(backgrounds),
            "led_color": random.choice(COLORS),
            "brightness": random.uniform(0.75, 1.15)
        }

        for category in CLASSES:
            grid = create_display(category)
            image = render_image(grid, style)

            image.save(
                DATASET_DIR
                / category
                / f"{category}_{number:04d}.png"
            )

    metadata = {
        "experiment": 3,
        "reference_pattern": "fixed digit 8",
        "images_per_class": IMAGES_PER_CLASS,
        "total_images": IMAGES_PER_CLASS * len(CLASSES),
        "classes": CLASSES,
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "data_type": "synthetic",
        "colour_independent_of_class": True,
        "shared_visual_style_per_image_group": True
    }

    with open(DATASET_DIR / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("Experiment 3 dataset generated!")
    print("Total images:", IMAGES_PER_CLASS * len(CLASSES))


if __name__ == "__main__":
    main()