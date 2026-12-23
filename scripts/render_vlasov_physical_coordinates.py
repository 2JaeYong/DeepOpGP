"""Render the saved VP test figure with physical x and v tick labels only.

The source PNG already contains the finalized test sample, predictions, intervals,
sensor markers, colour maps, and colour bars. This script deliberately modifies
only axis annotation: x in [0, 2 pi] and v in [-7, 7].
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "paper_figures" / "figure8_vlasov_poisson_normalized_source.png"
TARGET = PROJECT_ROOT / "paper_figures" / "figure8_vlasov_poisson.png"
TICK_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25)
LABEL_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 32)


def centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1]), text, fill="black", font=font)


def draw_x_axis(draw: ImageDraw.ImageDraw, left: int, right: int, bottom: int) -> None:
    draw.line((left, bottom, right, bottom), fill="black", width=4)
    for index, label in enumerate(["0", "π/2", "π", "3π/2", "2π"]):
        x = left + (right - left) * index / 4
        draw.line((x, bottom, x, bottom + 13), fill="black", width=4)
        centered(draw, (x, bottom + 20), label, TICK_FONT)
    centered(draw, ((left + right) / 2, bottom + 70), "x", LABEL_FONT)


def draw_y_axis(image: Image.Image, draw: ImageDraw.ImageDraw, left: int, top: int, bottom: int) -> None:
    draw.line((left, top, left, bottom), fill="black", width=4)
    for index, label in enumerate(["7", "3.5", "0", "−3.5", "−7"]):
        y = top + (bottom - top) * index / 4
        draw.line((left - 13, y, left, y), fill="black", width=4)
        box = draw.textbbox((0, 0), label, font=TICK_FONT)
        draw.text((left - 24 - (box[2] - box[0]), y - (box[3] - box[1]) / 2), label, fill="black", font=TICK_FONT)
    label = Image.new("RGBA", (48, 48), (255, 255, 255, 0))
    ImageDraw.Draw(label).text((12, 3), "v", fill="black", font=LABEL_FONT)
    label = label.rotate(90, expand=True)
    image.paste(label, (left - 94, int((top + bottom) / 2 - 24)), label)


def main() -> None:
    image = Image.open(SOURCE).convert("RGB")
    if image.size != (2289, 1363):
        raise ValueError(f"Unexpected source dimensions: {image.size}")

    draw = ImageDraw.Draw(image)
    columns = [(142, 657), (873, 1388), (1605, 2120)]
    rows = [(82, 583), (725, 1224)]

    # Remove only the old normalized labels and tick marks; raster panels and colour bars remain unchanged.
    draw.rectangle((0, 66, 144, 1240), fill="white")
    for left, right in columns:
        draw.rectangle((left - 50, 1219, right + 50, 1362), fill="white")

    for left, right in columns:
        draw_x_axis(draw, left, right, rows[1][1])
    for top, bottom in rows:
        draw_y_axis(image, draw, columns[0][0], top, bottom)

    image.save(TARGET, dpi=(300, 300))
    print(TARGET)


if __name__ == "__main__":
    main()
