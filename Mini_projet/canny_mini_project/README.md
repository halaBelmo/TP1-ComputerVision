# Mini-Project: Convolution Filters + Canny

This project implements the mini-project from pages 18-19 of the convolution filters lab.
The source instructions are kept in `TP_7_Convolutional_Filters_text.txt`.

Pipeline:

```text
Image -> Grayscale -> Noise Reduction -> Filtering -> Gradient -> Canny -> Edges
```

The application uses an interactive OpenCV interface with trackbars. It lets the user choose the filter, kernel size, and Canny thresholds.
The display includes a title bar, the current parameters, and labeled panels for each processing step.

## Project Structure

```text
canny_mini_project/
├── app.py
├── TP_7_Convolutional_Filters_text.txt
├── requirements.txt
└── README.md
```

## Installation

From this folder:

```bash
cd canny_mini_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Using the default image from the original project:

```bash
python app.py
```

Using another image:

```bash
python app.py --image path/to/image.jpg
```

Optional display panel size:

```bash
python app.py --image ../images/Originale.jpg --width 360
```

## Controls

- `Filter 0:Compare 1:G 2:M 3:B`
  - `0`: compare `Gaussian + Canny`, `Median + Canny`, and `Bilateral + Canny`
  - `1`: show the complete pipeline with Gaussian filtering
  - `2`: show the complete pipeline with Median filtering
  - `3`: show the complete pipeline with Bilateral filtering
- `Kernel 0:3 1:5 2:8 3:12`: filter kernel size.
  - `0`: `3x3`
  - `1`: `5x5`
  - `2`: `8x8`
  - `3`: `12x12`
- `Canny Low`: lower Canny threshold.
- `Canny High`: upper Canny threshold.

Press `ESC` or `q` to quit.

## Error Handling

The program checks that:

- the image path exists;
- OpenCV can read the image;
- the kernel size is selected from `3x3`, `5x5`, `8x8`, and `12x12`;
- Canny thresholds stay between `0` and `255`;
- the low threshold is not greater than the high threshold.

If the image path is invalid, the program prints a clear error message and exits.
