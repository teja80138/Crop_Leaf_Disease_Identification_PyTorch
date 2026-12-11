import argparse

from model_utils import predict_image


def main():
    parser = argparse.ArgumentParser(
        description="Predict a PlantVillage crop disease from an image."
    )
    parser.add_argument("--image", required=True, help="Path to a leaf image.")
    args = parser.parse_args()

    prediction = predict_image(args.image)
    print(f"Prediction: {prediction['label']}")
    print(f"Confidence: {prediction['confidence']:.2f}%")
    print("Class scores:")
    for score in prediction["scores"]:
        print(f"  {score['name']}: {score['score']:.4f}%")


if __name__ == "__main__":
    main()
