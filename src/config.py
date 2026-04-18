import os


PROJECT_TITLE = "AI-Powered Breast Cancer Prediction System"

# Streamlit theme
THEME = {
    "bg": "#0e0e0e",
    "text": "#f5f5dc",
    "accent": "#b22222",
    "card_bg": "#151515",
    "muted": "#a7a7a7",
    "success": "#2ecc71",
    "danger": "#b22222",
}


# Default dataset: YBI Foundation Cancer.csv (Breast Cancer Wisconsin Diagnostic with header)
DATA_URL_DEFAULT = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Cancer.csv"
DATA_URL = os.getenv("DATA_URL", DATA_URL_DEFAULT)


# Column names for the default UCI dataset (32 columns: id + diagnosis + 30 features).
# Used when the dataset has no header.
COLUMN_NAMES_UCI = [
    "id",
    "diagnosis",
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",
    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "concave points_se",
    "symmetry_se",
    "fractal_dimension_se",
    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "area_worst",
    "smoothness_worst",
    "compactness_worst",
    "concavity_worst",
    "concave points_worst",
    "symmetry_worst",
    "fractal_dimension_worst",
]


# Short, user-friendly explanations for the 30 features.
FEATURE_DESCRIPTIONS = {
    "radius_mean": "Average radius of the tumor cell nuclei.",
    "texture_mean": "Average texture (variation in gray-scale values).",
    "perimeter_mean": "Average perimeter of tumor cell nuclei.",
    "area_mean": "Average area of tumor cell nuclei.",
    "smoothness_mean": "Average local variation in radius lengths.",
    "compactness_mean": "Measure of compactness of the tumor shape.",
    "concavity_mean": "Severity of concave portions of tumor shapes.",
    "concave points_mean": "Number of concave points (tumor structure).",
    "symmetry_mean": "Symmetry of tumor cell nuclei.",
    "fractal_dimension_mean": "Fractal dimension of tumor cell nuclei.",
    "radius_se": "Standard error of radius.",
    "texture_se": "Standard error of texture.",
    "perimeter_se": "Standard error of perimeter.",
    "area_se": "Standard error of area.",
    "smoothness_se": "Standard error of smoothness.",
    "compactness_se": "Standard error of compactness.",
    "concavity_se": "Standard error of concavity.",
    "concave points_se": "Standard error of concave points.",
    "symmetry_se": "Standard error of symmetry.",
    "fractal_dimension_se": "Standard error of fractal dimension.",
    "radius_worst": "Worst (largest) radius observed.",
    "texture_worst": "Worst (largest) texture variation observed.",
    "perimeter_worst": "Worst (largest) perimeter observed.",
    "area_worst": "Worst (largest) area observed.",
    "smoothness_worst": "Worst (largest) smoothness variation observed.",
    "compactness_worst": "Worst (largest) compactness observed.",
    "concavity_worst": "Worst (largest) concavity observed.",
    "concave points_worst": "Worst (largest) concave points observed.",
    "symmetry_worst": "Worst (largest) symmetry variation observed.",
    "fractal_dimension_worst": "Worst (largest) fractal dimension observed.",
}


MEDICAL_IMAGES = {
    # Banner: high-resolution mammogram illustration (clearer than the diagram banner)
    "banner": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f1/Blausen_0628_Mammogram.png/1280px-Blausen_0628_Mammogram.png",
    # Malignant: pink ribbon (red accents are handled by UI styling)
    "malignant": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Pink_ribbon.svg/500px-Pink_ribbon.svg.png",
    # Benign: green check icon
    "benign": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/03/Green_check.svg/500px-Green_check.svg.png",
}


ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
EDA_DIR = os.path.join(ARTIFACT_DIR, "eda")

