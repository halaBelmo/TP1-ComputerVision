import argparse
from pathlib import Path

import cv2
import numpy as np


WINDOW_NAME = "Mini-Project: Convolution Filters + Canny"
DEFAULT_IMAGE = "../images/Originale.jpg"
PROJECT_DIR = Path(__file__).resolve().parent
BACKGROUND_COLOR = (36, 36, 36)
HEADER_COLOR = (28, 82, 118)
LABEL_COLOR = (24, 24, 24)
TEXT_COLOR = (245, 245, 245)
PANEL_GAP = 10
FILTERS = {
    1: "Gaussian",
    2: "Median",
    3: "Bilateral",
}
KERNEL_CHOICES = [3, 5, 8, 12]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactive OpenCV mini-project: filters, gradient, and Canny edges."
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Path to the input image. Default: {DEFAULT_IMAGE}",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=320,
        help="Display width for each panel. Default: 320",
    )
    return parser.parse_args()


def load_image(image_path):
    path = Path(image_path)
    if not path.exists() and not path.is_absolute():
        path = PROJECT_DIR / image_path

    if not path.exists():
        raise FileNotFoundError(f"Image path does not exist: {path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"OpenCV could not read this image: {path}")

    return image


def ensure_odd_kernel(value, minimum=3, maximum=31):
    value = int(value)
    value = max(minimum, min(value, maximum))

    if value % 2 == 0:
        value += 1

    if value > maximum:
        value = maximum if maximum % 2 == 1 else maximum - 1

    return value


def get_kernel_choice(index):
    index = max(0, min(int(index), len(KERNEL_CHOICES) - 1))
    return KERNEL_CHOICES[index]


def get_opencv_kernel_size(kernel):
    return ensure_odd_kernel(kernel, minimum=3, maximum=13)


def sanitize_thresholds(low, high):
    low = max(0, min(int(low), 255))
    high = max(0, min(int(high), 255))

    if low > high:
        low, high = high, low

    return low, high


def resize_to_width(image, width):
    height, current_width = image.shape[:2]
    ratio = width / current_width
    return cv2.resize(image, (width, int(height * ratio)), interpolation=cv2.INTER_AREA)


def to_bgr(image):
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def put_text(image, text, origin, scale=0.62, thickness=1, color=TEXT_COLOR):
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def add_label(image, label):
    labeled = to_bgr(image).copy()
    cv2.rectangle(labeled, (0, 0), (labeled.shape[1], 34), LABEL_COLOR, -1)
    put_text(labeled, label, (10, 24), scale=0.58)
    return labeled


def make_panel(image, label, width):
    return add_label(resize_to_width(image, width), label)


def stack_panels(panels, columns=2, title="", subtitle=""):
    if not panels:
        raise ValueError("No panels to display.")

    max_height = max(panel.shape[0] for panel in panels)
    max_width = max(panel.shape[1] for panel in panels)
    cell_height = max_height + PANEL_GAP
    cell_width = max_width + PANEL_GAP
    normalized = []

    for panel in panels:
        canvas = np.full((cell_height, cell_width, 3), BACKGROUND_COLOR, dtype=np.uint8)
        canvas[: panel.shape[0], : panel.shape[1]] = panel
        normalized.append(canvas)

    rows = []
    for index in range(0, len(normalized), columns):
        row = normalized[index : index + columns]
        while len(row) < columns:
            row.append(np.zeros_like(normalized[0]))
        rows.append(cv2.hconcat(row))

    grid = cv2.vconcat(rows)
    return add_header_and_footer(grid, title, subtitle)


def add_header_and_footer(image, title, subtitle):
    header_height = 64
    footer_height = 34
    width = image.shape[1]

    header = np.full((header_height, width, 3), HEADER_COLOR, dtype=np.uint8)
    footer = np.full((footer_height, width, 3), BACKGROUND_COLOR, dtype=np.uint8)

    put_text(header, title, (14, 27), scale=0.72, thickness=2)
    put_text(header, subtitle, (14, 52), scale=0.52)
    put_text(footer, "ESC or q: quit | Move trackbars to change filter, kernel, and Canny thresholds", (14, 23), scale=0.48)

    return cv2.vconcat([header, image, footer])


def apply_filter(gray_image, filter_id, kernel):
    cv_kernel = get_opencv_kernel_size(kernel)

    if filter_id == 1:
        return cv2.GaussianBlur(gray_image, (cv_kernel, cv_kernel), 0)

    if filter_id == 2:
        return cv2.medianBlur(gray_image, cv_kernel)

    if filter_id == 3:
        return cv2.bilateralFilter(gray_image, kernel, 75, 75)

    raise ValueError(f"Unknown filter id: {filter_id}")


def compute_gradient(filtered_image):
    sobel_x = cv2.Sobel(filtered_image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(filtered_image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    return cv2.convertScaleAbs(magnitude)


def run_pipeline(image, filter_id, kernel, low_threshold, high_threshold):
    # Complete pipeline required by the mini-project statement.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    filtered = apply_filter(denoised, filter_id, kernel)
    gradient = compute_gradient(filtered)
    edges = cv2.Canny(filtered, low_threshold, high_threshold)

    return {
        "gray": gray,
        "denoised": denoised,
        "filtered": filtered,
        "gradient": gradient,
        "edges": edges,
    }


def create_trackbars():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1100, 760)

    cv2.createTrackbar("Filter 0:Compare 1:G 2:M 3:B", WINDOW_NAME, 0, 3, lambda _: None)
    cv2.createTrackbar("Kernel 0:3 1:5 2:8 3:12", WINDOW_NAME, 1, 3, lambda _: None)
    cv2.createTrackbar("Canny Low", WINDOW_NAME, 50, 255, lambda _: None)
    cv2.createTrackbar("Canny High", WINDOW_NAME, 150, 255, lambda _: None)


def read_controls():
    filter_mode = cv2.getTrackbarPos("Filter 0:Compare 1:G 2:M 3:B", WINDOW_NAME)
    kernel_index = cv2.getTrackbarPos("Kernel 0:3 1:5 2:8 3:12", WINDOW_NAME)
    kernel = get_kernel_choice(kernel_index)
    low = cv2.getTrackbarPos("Canny Low", WINDOW_NAME)
    high = cv2.getTrackbarPos("Canny High", WINDOW_NAME)
    low, high = sanitize_thresholds(low, high)

    return filter_mode, kernel, low, high


def build_comparison_view(image, kernel, low, high, panel_width):
    # Side-by-side comparison requested on pages 18-19.
    panels = [make_panel(image, "Original image", panel_width)]

    for filter_id, filter_name in FILTERS.items():
        result = run_pipeline(image, filter_id, kernel, low, high)
        panels.append(make_panel(result["edges"], f"{filter_name} + Canny {kernel}x{kernel}", panel_width))

    return stack_panels(
        panels,
        columns=2,
        title="Filter Comparison",
        subtitle=f"Kernel {kernel}x{kernel} | Canny low={low}, high={high}",
    )


def build_pipeline_view(image, filter_id, kernel, low, high, panel_width):
    result = run_pipeline(image, filter_id, kernel, low, high)
    filter_name = FILTERS[filter_id]

    panels = [
        make_panel(image, "Image", panel_width),
        make_panel(result["gray"], "Grayscale", panel_width),
        make_panel(result["denoised"], "Noise reduction", panel_width),
        make_panel(result["filtered"], f"Filtering: {filter_name} {kernel}x{kernel}", panel_width),
        make_panel(result["gradient"], "Gradient", panel_width),
        make_panel(result["edges"], f"Canny edges ({low}, {high})", panel_width),
    ]

    return stack_panels(
        panels,
        columns=3,
        title=f"Complete Pipeline - {filter_name} + Canny",
        subtitle=f"Kernel {kernel}x{kernel} | Canny low={low}, high={high}",
    )


def main():
    args = parse_args()

    try:
        image = load_image(args.image)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1

    panel_width = max(180, min(args.width, 640))
    create_trackbars()

    print("Interactive controls:")
    print("  Filter: 0=Compare, 1=Gaussian, 2=Median, 3=Bilateral")
    print("  Kernel: 0=3x3, 1=5x5, 2=8x8, 3=12x12")
    print("  Canny Low / High: thresholds corrected automatically if needed")
    print("  Press ESC or q to quit.")

    while True:
        filter_mode, kernel, low, high = read_controls()

        if filter_mode == 0:
            view = build_comparison_view(image, kernel, low, high, panel_width)
        else:
            view = build_pipeline_view(image, filter_mode, kernel, low, high, panel_width)

        cv2.imshow(WINDOW_NAME, view)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
